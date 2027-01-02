#include <algorithm>
#include <cstddef>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "CondFormats/DataRecord/interface/HGCalDenseIndexInfoRcd.h"
#include "CondFormats/DataRecord/interface/HGCalElectronicsMappingRcd.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingModuleIndexer.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingParameterHost.h"
#include "CondFormats/HGCalObjects/interface/alpaka/HGCalMappingParameterDevice.h"
#include "DataFormats/HGCalDigi/interface/HGCalDigiHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalECONDPacketInfoHost.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalDigiDevice.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalECONDPacketInfoDevice.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/global/EDAnalyzer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaServices/interface/alpaka/AlpakaService.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/HGCalESProducerTools.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/HGCalPedestalAccumulatorHostAlgorithms.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/alpaka/HGCalPedestalAccumulatorAlgorithms.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace cms::alpakatools;

  /**
    @short this struct is used to hold "global" variables which need to be available after all the accumulation of pedestals has been made
    the instantiation is cached at run start and the assignments are made on the first occasion (first event)
  */
  struct HGCalPedestalRunState {
    mutable std::mutex mutex;
    mutable std::unique_ptr<Queue> queue;
    mutable std::optional<Device> device;
    mutable std::optional<hgcaldigi::HGCalPedestalAccumulatorsDevice> pedestalAccumulators;
    mutable std::optional<hgcaldigi::HGCalCMAccumulatorsDevice> cmAccumulators;
    mutable std::size_t nDigis = 0;
    mutable std::size_t nModules = 0;
  };

  /**
    @short takes care of accumulating the pedestals event by event and produce the regressed summary at the end of the run
  */
  class HGCalPedestalAnalyzer : public edm::global::EDAnalyzer<edm::RunCache<HGCalPedestalRunState>> {
  public:
    explicit HGCalPedestalAnalyzer(const edm::ParameterSet&);

    static void fillDescriptions(edm::ConfigurationDescriptions&);

    /**
     @short takes care of instantiating the run state struct to be cached
     */
    std::shared_ptr<HGCalPedestalRunState> globalBeginRun(edm::Run const&, edm::EventSetup const&) const override;

    /**
     @short steers the accumulation of pedestals
     */
    void analyze(edm::StreamID, edm::Event const&, edm::EventSetup const&) const override;

    /**
     @short steers the final regression
     */
    void globalEndRun(edm::Run const&, edm::EventSetup const&) const override;

  private:
    /**
     @short takes care initializing the run state members including the pedestal accumulators among others
    */
    void initialize(HGCalPedestalRunState const&, edm::EventSetup const&) const;

    /**
     @short this function takes care of serializing the result as a json file
     */
    void writeAsJSON(hgcaldigi::HGCalPedestalsHost const&,
                     hgcaldigi::HGCalCMPedestalsHost const&,
                     HGCalMappingModuleIndexer const&,
                     std::string const& outputJSON) const;

    const edm::EDGetTokenT<hgcaldigi::HGCalDigiHost> digisToken_;
    const edm::EDGetTokenT<hgcaldigi::HGCalECONDPacketInfoHost> econdToken_;
    const edm::ESGetToken<HGCalMappingModuleIndexer, HGCalElectronicsMappingRcd> moduleIndexerToken_,
        moduleIndexerEndRunToken_;
    const device::ESGetToken<hgcal::HGCalDenseIndexInfoDevice, HGCalDenseIndexInfoRcd> indexingToken_;
    const edm::ESGetToken<hgcal::HGCalDenseIndexInfoHost, HGCalDenseIndexInfoRcd> indexingEndRunToken_;
    const std::string outputJSON_;
    const HGCalPedestalAccumulatorAlgorithms algos_;
  };

  //
  HGCalPedestalAnalyzer::HGCalPedestalAnalyzer(const edm::ParameterSet& iConfig)
      : digisToken_{consumes<hgcaldigi::HGCalDigiHost>(iConfig.getParameter<edm::InputTag>("digis"))},
        econdToken_{consumes<hgcaldigi::HGCalECONDPacketInfoHost>(iConfig.getParameter<edm::InputTag>("econd"))},
        moduleIndexerToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("moduleIndexSource"))},
        moduleIndexerEndRunToken_{
            esConsumes<edm::TransitionAction::EndRun>(iConfig.getParameter<edm::ESInputTag>("moduleIndexSource"))},
        indexingToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("indexingSource"))},
        indexingEndRunToken_{
            esConsumes<edm::TransitionAction::EndRun>(iConfig.getParameter<edm::ESInputTag>("indexingSource"))},
        outputJSON_{iConfig.getParameter<std::string>("outputJSON")},
        algos_{iConfig.getParameter<int>("n_blocks"), iConfig.getParameter<int>("n_threads")} {}

  //
  void HGCalPedestalAnalyzer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("digis", edm::InputTag("hgcalDigis"));
    desc.add<edm::InputTag>("econd", edm::InputTag("hgcalDigis"));
    desc.add<edm::ESInputTag>("moduleIndexSource", edm::ESInputTag{})->setComment("Label for module typecode indexer");
    desc.add<edm::ESInputTag>("indexingSource", edm::ESInputTag{})->setComment("Label for dense channel indexer");
    desc.add<std::string>("outputJSON", "hgcal_pedestals_{run}.json");
    desc.add<int>("n_blocks", 1);
    desc.add<int>("n_threads", 128);

    edm::ParameterSetDescription alpaka;
    alpaka.setAllowAnything();
    desc.addUntracked<edm::ParameterSetDescription>("alpaka", alpaka);
    descriptions.addWithDefaultLabel(desc);
  }

  //
  std::shared_ptr<HGCalPedestalRunState> HGCalPedestalAnalyzer::globalBeginRun(edm::Run const&,
                                                                               edm::EventSetup const&) const {
    return std::make_shared<HGCalPedestalRunState>();
  }

  //
  void HGCalPedestalAnalyzer::initialize(HGCalPedestalRunState const& state, edm::EventSetup const& iSetup) const {
    //already initialized, nothing to do
    if (state.queue)
      return;

    //set device and queue
    auto availableDevices = cms::alpakatools::devices<Platform>();
    if (availableDevices.empty())
      throw cms::Exception("ValueError") << "Alpaka devices are not found: cannot initialize accumulators";
    state.device.emplace(availableDevices.front());
    state.queue = std::make_unique<Queue>(*state.device);

    //book accumulators
    auto const& moduleIndexer = iSetup.getData(moduleIndexerToken_);
    state.nDigis = moduleIndexer.maxDataSize();
    state.nModules = moduleIndexer.maxModulesCount();

    hgcaldigi::HGCalPedestalAccumulatorsHost hostPedestalAccumulators(state.nDigis);
    for (std::size_t index = 0; index < state.nDigis; ++index) {
      auto accumulator = hostPedestalAccumulators.view()[index];
      accumulator.N() = 0.;
      accumulator.A() = 0.;
      accumulator.AA() = 0.;
      accumulator.AC() = hgcaldigi::VecCM::Zero();
    }

    hgcaldigi::HGCalCMAccumulatorsHost hostCMAccumulators(state.nModules);
    for (std::size_t index = 0; index < state.nModules; ++index) {
      auto accumulator = hostCMAccumulators.view()[index];
      accumulator.N() = 0.;
      accumulator.C() = hgcaldigi::VecCM::Zero();
      accumulator.CC() = hgcaldigi::MatCM::Zero();
    }

    //copy from host to device
    state.pedestalAccumulators.emplace(*state.queue, state.nDigis);
    state.cmAccumulators.emplace(*state.queue, state.nModules);
    alpaka::memcpy(*state.queue, state.pedestalAccumulators->buffer(), hostPedestalAccumulators.const_buffer());
    alpaka::memcpy(*state.queue, state.cmAccumulators->buffer(), hostCMAccumulators.const_buffer());
    alpaka::wait(*state.queue);
  }

  //
  void HGCalPedestalAnalyzer::analyze(edm::StreamID, edm::Event const& iEvent, edm::EventSetup const& iSetup) const {
    //check if alpaka service is available
    edm::Service<ALPAKA_TYPE_ALIAS(AlpakaService)> service;
    if (!service || !service->enabled()) {
      edm::LogWarning("analyze") << "No alpaka service enabled!";
      return;
    }

    //check if the cached run state with the accumulators is available
    auto const* state = runCache(iEvent.getRun().index());
    if (state == nullptr)
      throw cms::Exception("ValueError") << "Cannot find accumulators for this run!!!";

    //accumulators perform non-atomic operations : serialize its access
    std::lock_guard lock(state->mutex);
    initialize(*state, iSetup);

    //read from event and copy to device
    auto const& hostDigis = iEvent.get(digisToken_);
    auto const& hostEcondPackets = iEvent.get(econdToken_);
    const auto nEventDigis = static_cast<std::size_t>(hostDigis.view().metadata().size());
    const auto nEventModules = static_cast<std::size_t>(hostEcondPackets.view().metadata().size());
    device::EventSetup deviceSetup(iSetup, *state->device);
    auto const& denseIndex = deviceSetup.getData(indexingToken_);
    hgcaldigi::HGCalDigiDevice deviceDigis(*state->queue, nEventDigis);
    hgcaldigi::HGCalECONDPacketInfoDevice deviceEcondPackets(*state->queue, nEventModules);
    alpaka::memcpy(*state->queue, deviceDigis.buffer(), hostDigis.const_buffer());
    alpaka::memcpy(*state->queue, deviceEcondPackets.buffer(), hostEcondPackets.const_buffer());

    //accumulate
    algos_.munch(*state->queue,
                 deviceDigis,
                 deviceEcondPackets,
                 denseIndex,
                 *state->pedestalAccumulators,
                 *state->cmAccumulators);
  }

  //
  void HGCalPedestalAnalyzer::globalEndRun(edm::Run const& iRun, edm::EventSetup const& iSetup) const {
    auto const* state = runCache(iRun.index());
    if (state == nullptr || !state->queue) {
      edm::LogWarning("globalEndRun") << " state is null or queue is unavailable! cannot perform final regression!";
      return;
    }

    //lock again for serial execution of the regression
    std::lock_guard lock(state->mutex);
    auto const& denseIndex = iSetup.getData(indexingEndRunToken_);
    hgcaldigi::HGCalPedestalsDevice devicePedestals(*state->queue, state->nDigis);
    hgcaldigi::HGCalCMPedestalsDevice deviceCMPedestals(*state->queue, state->nModules);
    algos_.finalize(
        *state->queue, *state->pedestalAccumulators, *state->cmAccumulators, devicePedestals, deviceCMPedestals);

    //copy result back to host
    hgcaldigi::HGCalPedestalAccumulatorsHost hostPedestalAccumulators(state->nDigis);
    hgcaldigi::HGCalPedestalsHost hostPedestals(state->nDigis);
    hgcaldigi::HGCalCMPedestalsHost hostCMPedestals(state->nModules);
    alpaka::memcpy(*state->queue, hostPedestalAccumulators.buffer(), state->pedestalAccumulators->buffer());
    alpaka::memcpy(*state->queue, hostPedestals.buffer(), devicePedestals.buffer());
    alpaka::memcpy(*state->queue, hostCMPedestals.buffer(), deviceCMPedestals.buffer());
    alpaka::wait(*state->queue);
    hgcaldigi::regressPedestals(hostPedestalAccumulators, hostPedestals, hostCMPedestals, denseIndex);

    auto const& moduleIndexer = iSetup.getData(moduleIndexerEndRunToken_);
    std::string outputFilename = outputJSON_;
    const std::string runPlaceholder = "{run}";
    const auto runPlaceholderPosition = outputFilename.find(runPlaceholder);
    if (runPlaceholderPosition != std::string::npos)
      outputFilename.replace(runPlaceholderPosition, runPlaceholder.size(), std::to_string(iRun.run()));
    writeAsJSON(hostPedestals, hostCMPedestals, moduleIndexer, outputFilename);
  }

  //
  void HGCalPedestalAnalyzer::writeAsJSON(hgcaldigi::HGCalPedestalsHost const& hostPedestals,
                                          hgcaldigi::HGCalCMPedestalsHost const& hostCMPedestals,
                                          HGCalMappingModuleIndexer const& moduleIndexer,
                                          std::string const& outputJSON) const {
    json output = json::object();

    //loop over modules
    for (auto const& [moduleTypecode, indices] : moduleIndexer.typecodeMap()) {
      const auto [fedid, modid] = indices;
      const std::size_t moduleIndex = moduleIndexer.getIndexForModule(fedid, modid);
      const std::size_t channelOffset = moduleIndexer.getIndexForModuleData(moduleTypecode);
      const std::size_t nChannels = moduleIndexer.getNumChannels(moduleTypecode);

      //fill data of this module
      json moduleData;
      moduleData["adc_ped"] = json::array();
      moduleData["adc_rms"] = json::array();
      moduleData["beta"] = json::array();
      moduleData["cm_pedestal"] = json::array();
      moduleData["cm_noise"] = json::array();

      //channel specific info
      for (std::size_t channel = 0; channel < nChannels; ++channel) {
        auto const pedestal = hostPedestals.view()[channelOffset + channel];
        moduleData["adc_ped"].push_back(pedestal.p());
        moduleData["adc_rms"].push_back(pedestal.n());
        json beta = json::array();
        for (Eigen::Index cmIndex = 0; cmIndex < hgcaldigi::VecCM::SizeAtCompileTime; ++cmIndex)
          beta.push_back(pedestal.beta()(cmIndex));
        moduleData["beta"].push_back(std::move(beta));
      }

      //common mode info
      auto const cmPedestal = hostCMPedestals.view()[moduleIndex];
      for (Eigen::Index cmIndex = 0; cmIndex < hgcaldigi::VecCM::SizeAtCompileTime; ++cmIndex) {
        moduleData["cm_pedestal"].push_back(cmPedestal.p()(cmIndex));
        moduleData["cm_noise"].push_back(cmPedestal.n()(cmIndex));
      }
      output[moduleTypecode] = std::move(moduleData);
    }

    //save to file
    std::ofstream outputFile(outputJSON);
    if (!outputFile)
      throw cms::Exception("I/O error") << "Could not open HGCal pedestal JSON output file '" << outputJSON << "'";
    outputFile << output.dump() << '\n';
    if (!outputFile)
      throw cms::Exception("I/O error") << "Failed while writing HGCal pedestal JSON output file '" << outputJSON
                                        << "'";
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(HGCalPedestalAnalyzer);
