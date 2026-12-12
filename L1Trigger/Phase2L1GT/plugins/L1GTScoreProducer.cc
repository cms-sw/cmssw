#include "CommonTools/Utils/interface/StringObjectFunction.h"
#include "DataFormats/L1Trigger/interface/P2GTCandidate.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "L1Trigger/L1TML/interface/AlkaidModel.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

class L1GTScoreProducer : public edm::stream::EDProducer<edm::GlobalCache<l1t::AlkaidModel>> {
  using Model = l1t::AlkaidModel;
  using Collection = l1t::P2GTCandidateCollection;
  using Getter = StringObjectFunction<l1t::P2GTCandidate>;
  using PSets = std::vector<edm::ParameterSet>;
  using Features = std::vector<std::string>;

  struct InputSpec {
    edm::EDGetTokenT<Collection> token;
    std::size_t count;
    std::vector<std::optional<Getter>> getters;
  };

public:
  static std::unique_ptr<Model> initializeGlobalCache(const edm::ParameterSet& cfg) {
    std::size_t width = 0;
    for (const auto& p : cfg.getParameter<PSets>("inputs"))
      width += p.getParameter<unsigned int>("nObjects") * p.getParameter<Features>("features").size();

    return std::make_unique<Model>(edm::FileInPath(cfg.getParameter<std::string>("modelPath")).fullPath(),
                                   width,
                                   cfg.getParameter<unsigned int>("nOutputs"));
  }

  static void globalEndJob(const Model*) {}

  L1GTScoreProducer(const edm::ParameterSet& cfg, const Model* model)
      : sortByPT_(cfg.getParameter<bool>("sortByPT")), input_(model->nInputs()), output_(model->nOutputs()) {
    for (const auto& p : cfg.getParameter<PSets>("inputs")) {
      auto& spec = inputs_.emplace_back();
      spec.token = consumes<Collection>(p.getParameter<edm::InputTag>("tag"));
      spec.count = p.getParameter<unsigned int>("nObjects");
      for (const auto& feature : p.getParameter<Features>("features")) {
        auto& getter = spec.getters.emplace_back();
        if (feature != "valid")
          getter.emplace(feature);
      }
    }
    produces<std::vector<float>>();
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<std::string>("modelPath")->setComment("CMSSW search path to the ALIR .json or .json.gz file");
    desc.add<unsigned int>("nOutputs", 1);
    desc.add<bool>("sortByPT", true);
    edm::ParameterSetDescription input;
    input.add<edm::InputTag>("tag");
    input.add<unsigned int>("nObjects", 1);
    input.add<Features>("features")->setComment("Ordered candidate expressions or valid for slot occupancy");
    desc.addVPSet("inputs", input, PSets{});
    descriptions.add("l1tGTScoreProducer", desc);
  }

private:
  void produce(edm::Event& event, const edm::EventSetup&) override {
    std::fill(input_.begin(), input_.end(), 0.);
    std::size_t offset = 0;
    for (const auto& spec : inputs_) {
      const auto& objects = event.get(spec.token);
      const auto count = std::min(spec.count, objects.size());
      if (sortByPT_) {
        order_.resize(objects.size());
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::stable_sort(
            order_.begin(), order_.end(), [&](auto a, auto b) { return pt_(objects[a]) > pt_(objects[b]); });
      }

      auto pos = offset;
      for (std::size_t k = 0; k < count; ++k) {
        const auto& object = objects[sortByPT_ ? order_[k] : k];
        for (const auto& getter : spec.getters)
          input_[pos++] = getter ? (*getter)(object) : 1.;
      }
      offset += spec.count * spec.getters.size();
    }

    globalCache()->evaluate(input_, output_, scratch_);
    event.put(std::make_unique<std::vector<float>>(output_.begin(), output_.end()));
  }

  bool sortByPT_;
  Getter pt_{"hwPT_toInt"};
  std::vector<InputSpec> inputs_;
  std::vector<std::size_t> order_;
  std::vector<double> input_;
  std::vector<double> output_;
  Model::Scratch scratch_;
};

DEFINE_FWK_MODULE(L1GTScoreProducer);
