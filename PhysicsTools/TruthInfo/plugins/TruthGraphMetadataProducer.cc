// Original author: Felice Pantaleo (CERN) <felice.pantaleo@cern.ch>
//
// Writes truth::GraphMetadata once per run. The configuration of each graph producer comes
// from the parameter set of the job that made its product in this job, and the configuration
// of the generator from the latest job that has it, so the metadata describes the modules
// that ran and cannot drift from them.

#include <algorithm>
#include <cctype>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DataFormats/Provenance/interface/ProcessHistory.h"
#include "DataFormats/Provenance/interface/ProductDescription.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ParameterSet/interface/Registry.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Version/interface/GetReleaseVersion.h"

#include "PhysicsTools/TruthInfo/interface/TruthLevels.h"
#include "SimDataFormats/TruthInfo/interface/GraphMetadata.h"

namespace {

  // A release name without the quotes that edm::getReleaseVersion() puts around it.
  std::string releaseName(std::string release) {
    if (release.size() >= 2 && release.front() == '"' && release.back() == '"')
      release = release.substr(1, release.size() - 2);
    return release;
  }

  // A module's parameter set and the release of the job that ran it.
  struct ModuleConfig {
    edm::ParameterSet pset;
    std::string release;
  };

  std::optional<ModuleConfig> moduleIn(edm::ParameterSet const& process,
                                       std::string const& label,
                                       std::string const& release) {
    if (label.empty() || !process.existsAs<edm::ParameterSet>(label))
      return std::nullopt;
    return ModuleConfig{process.getParameterSet(label), releaseName(release)};
  }

  // The processes that made a product of a module, see productsOf.
  using ProducingProcesses = std::vector<std::string>;

  bool contains(ProducingProcesses const& processes, std::string const& name) {
    return std::find(processes.begin(), processes.end(), name) != processes.end();
  }

  // The module with this label in the latest job, this one included, that has it. With
  // producers, a job that did not make a product of the module in this job is skipped.
  std::optional<ModuleConfig> findModule(edm::ParameterSet const& thisProcess,
                                         edm::ProcessHistory const& history,
                                         std::string const& label,
                                         ProducingProcesses const* producers = nullptr) {
    auto const accepted = [producers](std::string const& process) {
      return producers == nullptr || contains(*producers, process);
    };
    if (accepted(thisProcess.getParameter<std::string>("@process_name")))
      if (auto found = moduleIn(thisProcess, label, edm::getReleaseVersion()))
        return found;
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
      if (!accepted(it->processName()))
        continue;
      if (auto const* process = edm::pset::Registry::instance()->getMapped(it->parameterSetID()))
        if (auto found = moduleIn(*process, label, it->releaseVersion()))
          return found;
    }
    return std::nullopt;
  }

  std::string moduleType(edm::ParameterSet const& pset) { return pset.getParameter<std::string>("@module_type"); }

  // A parameter of a module, or the fallback when the job that ran the module did not have
  // the parameter: an earlier release can have fewer parameters.
  template <typename T>
  T parameterOr(edm::ParameterSet const& pset, std::string const& name, T fallback) {
    return pset.existsAs<T>(name) ? pset.getParameter<T>(name) : std::move(fallback);
  }

  std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
  }

  // Every InputTag list of a module whose name ends with one of the suffixes, ignoring case,
  // as encoded tags: simHitCollections and trackerSimHitCollections both end with
  // "simhitcollections".
  std::vector<std::string> collections(edm::ParameterSet const& pset, std::vector<std::string> const& suffixes) {
    std::vector<std::string> out;
    for (auto const& name : pset.getParameterNamesForType<std::vector<edm::InputTag>>()) {
      auto const lowerName = lowercase(name);
      for (auto const& suffix : suffixes) {
        auto const lowerSuffix = lowercase(suffix);
        if (lowerName.ends_with(lowerSuffix)) {
          for (auto const& tag : pset.getParameter<std::vector<edm::InputTag>>(name))
            out.push_back(tag.encode());
          break;
        }
      }
    }
    return out;
  }

  void addEnergyConvention(truth::GraphMetadata& out, std::string subdetector, std::string convention) {
    out.energySubdetectors.push_back(std::move(subdetector));
    out.energyConventions.push_back(std::move(convention));
  }

}  // namespace

class TruthGraphMetadataProducer : public edm::global::EDProducer<edm::BeginRunProducer> {
public:
  explicit TruthGraphMetadataProducer(edm::ParameterSet const& cfg)
      : graphProducer_(cfg.getParameter<std::string>("graphProducer")),
        rawGraphProducer_(cfg.getParameter<std::string>("rawGraphProducer")),
        hitIndexProducer_(cfg.getParameter<std::string>("hitIndexProducer")),
        generatorLabel_(cfg.getParameter<std::string>("generatorLabel")),
        generatorName_(cfg.getParameter<std::string>("generatorName")),
        generatorVersion_(cfg.getParameter<std::string>("generatorVersion")),
        generatorFragment_(cfg.getParameter<std::string>("generatorFragment")) {
    produces<truth::GraphMetadata, edm::TransitionAction::BeginRun>();
    // The product type of each graph producer.
    std::vector<std::pair<std::string, std::string>> const products{{rawGraphProducer_, "TruthGraph"},
                                                                    {graphProducer_, "truth::Graph"},
                                                                    {hitIndexProducer_, "truth::LogicalGraphHitIndex"}};
    callWhenNewProductsRegistered([this, products](edm::ProductDescription const& product) {
      if (!product.present())
        return;
      for (auto const& [label, type] : products) {
        if (label.empty() || product.moduleLabel() != label || product.className() != type)
          continue;
        auto& processes = producingProcesses_[label];
        if (!contains(processes, product.processName()))
          processes.push_back(product.processName());
      }
    });
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<std::string>("graphProducer", "truthLogicalGraphProducer")
        ->setComment("Label of the TruthLogicalGraphProducer.");
    desc.add<std::string>("rawGraphProducer", "mix")
        ->setComment("Label of the module that builds the raw graph: a TruthGraphProducer, or the MixingModule.");
    desc.add<std::string>("hitIndexProducer", "truthLogicalGraphHitIndexProducer")
        ->setComment("Label of the TruthLogicalGraphHitIndexProducer. Empty when the job builds no hit index.");
    desc.add<std::string>("generatorLabel", "generator")->setComment("Label of the generator module.");
    desc.add<std::string>("generatorName", "")->setComment("Name of the generator program.");
    desc.add<std::string>("generatorVersion", "")->setComment("Version of the generator program.");
    desc.add<std::string>("generatorFragment", "")->setComment("Name of the generator fragment.");
    descriptions.addWithDefaultLabel(desc);
  }

  void produce(edm::StreamID, edm::Event&, edm::EventSetup const&) const override {}

  ProducingProcesses const& productsOf(std::string const& label) const {
    static const ProducingProcesses none;
    auto const it = producingProcesses_.find(label);
    return it == producingProcesses_.end() ? none : it->second;
  }

  void globalBeginRunProduce(edm::Run& run, edm::EventSetup const&) const override {
    auto out = std::make_unique<truth::GraphMetadata>();
    edm::ParameterSet const& thisProcess = edm::getProcessParameterSetContainingModule(moduleDescription());
    edm::ProcessHistory const& history = run.processHistory();
    out->generatorName = generatorName_;
    out->generatorVersion = generatorVersion_;
    out->generatorFragment = generatorFragment_;
    if (auto generator = findModule(thisProcess, history, generatorLabel_)) {
      out->generatorModule = moduleType(generator->pset);
      out->generatorCmsswVersion = generator->release;
      out->generatorConfig = generator->pset.dump();
    }

    if (auto raw = findModule(thisProcess, history, rawGraphProducer_, &productsOf(rawGraphProducer_))) {
      edm::ParameterSet const& pset = raw->pset;
      if (moduleType(pset) == "MixingModule") {
        auto const digitizers = parameterOr(pset, "digitizers", edm::ParameterSet());
        if (digitizers.existsAs<edm::ParameterSet>("truthGraph")) {
          auto const& accumulator = digitizers.getParameterSet("truthGraph");
          if (pset.existsAs<edm::ParameterSet>("input")) {
            out->buildMode = truth::GraphMetadata::BuildMode::GenSimMixed;
            out->pileupBunchCrossings = parameterOr(accumulator, "pileupBunchCrossings", std::vector<int32_t>());
          } else {
            out->buildMode = truth::GraphMetadata::BuildMode::GenSim;
          }
          out->rawGraphProducerConfig = accumulator.dump();
        }
      } else {
        out->buildMode = parameterOr(pset, "simTracks", edm::InputTag()).label().empty()
                             ? truth::GraphMetadata::BuildMode::GenOnly
                             : truth::GraphMetadata::BuildMode::GenSim;
        out->rawGraphProducerConfig = pset.dump();
      }
    }
    if (out->buildMode == truth::GraphMetadata::BuildMode::Unknown)
      edm::LogWarning("TruthGraphMetadataProducer")
          << "No TruthGraph product of the module '" << rawGraphProducer_ << "' in this job, "
          << "or a MixingModule without the truthGraph accumulator: the build mode is Unknown.";

    if (auto graph = findModule(thisProcess, history, graphProducer_, &productsOf(graphProducer_))) {
      edm::ParameterSet const& pset = graph->pset;
      out->cmsswVersion = graph->release;
      auto const selection = parameterOr(pset, "postProcessing", edm::ParameterSet());
      out->presetName = parameterOr(selection, "presetName", std::string());
      out->signalSeedPdgIds = parameterOr(selection, "seedPdgIds", std::vector<int32_t>());
      out->seedHadronFlavors = parameterOr(selection, "seedHadronFlavors", std::vector<int32_t>());
      out->reconstructablePdgIds = parameterOr(selection, "reconstructablePdgIds", std::vector<int32_t>());
      out->collapseIntermediateGenParticles = parameterOr(selection, "collapseIntermediateGenParticles", false);
      out->dropHitlessSimSubgraphs = parameterOr(selection, "dropHitlessSimSubgraphs", false);
      if (out->dropHitlessSimSubgraphs)
        out->pruningSimHitCollections = collections(pset, {"SimHitCollections"});
      out->graphProducerConfig = pset.dump();
    }

    for (auto const& row : truth::kLevelTable) {
      out->levelNames.emplace_back(row.name);
      out->levelFlags.push_back(static_cast<uint32_t>(row.flag));
    }
    out->levelNames.emplace_back(truth::kSignalLevelName);
    out->levelFlags.push_back(static_cast<uint32_t>(truth::LevelFlag::Signal));

    if (auto index = findModule(thisProcess, history, hitIndexProducer_, &productsOf(hitIndexProducer_))) {
      edm::ParameterSet const& pset = index->pset;
      out->hitIndexChannels = parameterOr(pset, "subdetectors", std::vector<std::string>());
      out->hitIndexInputs = collections(pset, {"SimHitCollections", "DigiSimLinks"});
      out->hitIndexConfig = pset.dump();
      for (auto const& channel : out->hitIndexChannels) {
        if (channel == "Calo") {
          addEnergyConvention(*out, "HGCAL", "GeV deposited in the active material");
          addEnergyConvention(*out, "ECAL barrel", "GeV deposited in the active material");
          addEnergyConvention(*out, "HCAL barrel, endcap, outer", "GeV deposited in the active material");
          addEnergyConvention(*out,
                              "HF",
                              pset.existsAs<std::vector<double>>("hfSamplingFactors")
                                  ? "GeV: photoelectrons divided by the HF digitizer samplingFactor"
                                  : "photoelectrons (HCalSD stores 1 GeV for each photoelectron)");
        } else {
          addEnergyConvention(*out, channel, "GeV energy loss of the sim hit");
        }
      }
    }

    run.put(std::move(out));
  }

private:
  const std::string graphProducer_;
  const std::string rawGraphProducer_;
  const std::string hitIndexProducer_;
  const std::string generatorLabel_;
  const std::string generatorName_;
  const std::string generatorVersion_;
  const std::string generatorFragment_;
  // For each module label, the processes that made one of its products. Filled while the
  // products are registered, read-only afterwards.
  std::map<std::string, ProducingProcesses> producingProcesses_;
};

DEFINE_FWK_MODULE(TruthGraphMetadataProducer);
