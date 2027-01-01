#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

// user include files
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/ReusableObjectHolder.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/transform.h"
#include "GeneratorInterface/Core/interface/LHEWeightHelper.h"
#include "GeneratorInterface/LHEInterface/interface/LHEEvent.h"
#include "GeneratorInterface/LHEInterface/interface/LHERunInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/GenWeightInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/LHEEventProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/LHERunInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/UnknownWeightGroupInfo.h"

struct GenWeightInfoProdData {
  bool makeNewProduct;
  GenWeightInfoProduct product;
};

class LHEWeightProductProducer
    : public edm::global::EDProducer<edm::RunCache<GenWeightInfoProdData>, edm::BeginRunProducer> {
public:
  explicit LHEWeightProductProducer(const edm::ParameterSet& iConfig);
  ~LHEWeightProductProducer() override;
  void produce(edm::StreamID, edm::Event&, const edm::EventSetup&) const override;
  void globalBeginRunProduce(edm::Run& run, edm::EventSetup const& es) const override;
  void globalEndRunProduce(edm::Run& run, edm::EventSetup const& es) const {};
  std::shared_ptr<GenWeightInfoProdData> globalBeginRun(edm::Run const& run, edm::EventSetup const& es) const override;
  void globalEndRun(edm::Run const& iRun, edm::EventSetup const&) const override {}
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  gen::LHEWeightHelper weightHelper_;
  const std::vector<std::string> lheLabels_;
  std::vector<edm::EDGetTokenT<LHEEventProduct>> lheEventTokens_;
  std::vector<edm::EDGetTokenT<LHERunInfoProduct, edm::Run>> lheRunInfoTokens_;
  std::vector<edm::EDGetTokenT<GenWeightInfoProduct, edm::Run>> weightInfoTokens_;
  edm::EDPutTokenT<GenWeightInfoProduct> groupPutToken_;
  edm::EDPutTokenT<LHEEventProduct> lheCopyPutToken_;
  bool allowUnassociated_;
};

LHEWeightProductProducer::LHEWeightProductProducer(const edm::ParameterSet& iConfig)
    : lheLabels_(iConfig.getParameter<std::vector<std::string>>("lheSourceLabels")),
      lheEventTokens_(
          edm::vector_transform(lheLabels_, [this](const std::string& tag) { return consumes<LHEEventProduct>(tag); })),
      lheRunInfoTokens_(
          edm::vector_transform(lheLabels_,
                                [this](const std::string& tag) {
                                  return consumes<LHERunInfoProduct, edm::Run, edm::TransitionAction::BeginRun>(tag);
                                })),
      weightInfoTokens_(
          edm::vector_transform(iConfig.getParameter<std::vector<edm::InputTag>>("weightProductLabels"),
                                [this](const edm::InputTag& tag) {
                                  return consumes<GenWeightInfoProduct, edm::Run, edm::TransitionAction::BeginRun>(tag);
                                })),
      groupPutToken_(produces<GenWeightInfoProduct, edm::TransitionAction::BeginRun>()),
      allowUnassociated_(iConfig.getUntrackedParameter<bool>("allowUnassociatedWeights")) {
  produces<GenWeightProduct>();
  if (iConfig.getParameter<bool>("produceLHEEventCopy"))
    lheCopyPutToken_ = produces<LHEEventProduct>();
  weightHelper_.setFailIfInvalidXML(iConfig.getUntrackedParameter<bool>("failIfInvalidXML"));
  weightHelper_.setDebug(iConfig.getUntrackedParameter<bool>("debug"));
  weightHelper_.setGuessPSWeightIdx(iConfig.getUntrackedParameter<bool>("guessPSWeightIdx"));
}

LHEWeightProductProducer::~LHEWeightProductProducer() {}

void LHEWeightProductProducer::produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const {
  const auto& productInfo = *runCache(iEvent.getRun().index());

  if (!productInfo.makeNewProduct)
    return;

  const bool makeCopy = !lheCopyPutToken_.isUninitialized();
  edm::Handle<LHEEventProduct> lheEventInfo;
  for (const auto& token : lheEventTokens_) {
    const auto candidate = iEvent.getHandle(token);
    if (!candidate.isValid())
      continue;
    if (lheEventInfo.isValid())
      throw cms::Exception("GenWeightSlimming") << "Multiple source LHE event products cannot be slimmed into one.";
    lheEventInfo = candidate;
    if (!makeCopy)
      break;
  }

  if (!lheEventInfo.isValid())
    return;

  const auto& original = lheEventInfo->weights();
  auto weightProduct = weightHelper_.weightProduct(productInfo.product, original, lheEventInfo->originalXWGTUP());
  if (makeCopy) {
    if (!original.empty()) {
      const auto restored = weightProduct->lheWeightsInHeaderOrder(productInfo.product);
      if (!std::equal(
              original.begin(), original.end(), restored.begin(), restored.end(), [](const auto& a, const auto& b) {
                return a.id == b.id && a.wgt == b.wgt;
              }))
        throw cms::Exception("GenWeightSlimming") << "The grouped LHE product does not reproduce the source weights.";
    }
    auto copy = std::make_unique<LHEEventProduct>(*lheEventInfo);
    copy->clearWeights();
    iEvent.put(lheCopyPutToken_, std::move(copy));
  }
  iEvent.put(std::move(weightProduct));
}

std::shared_ptr<GenWeightInfoProdData> LHEWeightProductProducer::globalBeginRun(edm::Run const& run,
                                                                                edm::EventSetup const& es) const {
  bool hasWeightProduct = false;
  edm::Handle<GenWeightInfoProduct> weightInfoHandle;
  for (auto& token : weightInfoTokens_) {
    run.getByToken(token, weightInfoHandle);
    if (weightInfoHandle.isValid()) {
      hasWeightProduct = true;
      break;
    }
  }
  GenWeightInfoProdData productInfo;
  productInfo.makeNewProduct = !hasWeightProduct;
  if (hasWeightProduct)
    return std::make_shared<GenWeightInfoProdData>(productInfo);

  edm::Handle<LHERunInfoProduct> lheRunInfoHandle;
  for (auto& label : lheLabels_) {
    run.getByLabel(label, lheRunInfoHandle);
    if (lheRunInfoHandle.isValid()) {
      break;
    }
  }
  if (!lheRunInfoHandle.isValid()) {
    if (allowUnassociated_)
      productInfo.product.addWeightGroupInfo(gen::UnknownWeightGroupInfo("unassociated"));
    return std::make_shared<GenWeightInfoProdData>(productInfo);
  }

  typedef std::vector<LHERunInfoProduct::Header>::const_iterator header_cit;
  LHERunInfoProduct::Header headerWeightInfo;
  for (header_cit iter = lheRunInfoHandle->headers_begin(); iter != lheRunInfoHandle->headers_end(); iter++) {
    if (iter->tag() == "initrwgt") {
      headerWeightInfo = *iter;
      break;
    }
  }

  gen::WeightGroupInfoContainer groups;
  try {
    groups = weightHelper_.parseWeights(headerWeightInfo.lines(), allowUnassociated_);
  } catch (cms::Exception& e) {
    std::string error = e.what();
    error +=
        "\n   NOTE: if you want to attempt to repair the header, set "
        "failIfInvalidXML = False "
        "in the configuration file (current value is ";
    error += weightHelper_.failIfInvalidXML() ? "True" : "False";
    error +=
        ")\n.If you set this flag and the error persists, the issue "
        " is fatal and must be solved at the LHE/gridpack level.";
    throw cms::Exception("LHEWeightProductProducer") << error;
  }
  // Need copy for the run cache
  productInfo.product = GenWeightInfoProduct(groups);
  return std::make_shared<GenWeightInfoProdData>(productInfo);
}

void LHEWeightProductProducer::globalBeginRunProduce(edm::Run& run, const edm::EventSetup& es) const {
  const auto& productInfo = *runCache(run.index());
  run.emplace(groupPutToken_, productInfo.product);
}

void LHEWeightProductProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<std::vector<std::string>>("lheSourceLabels", std::vector<std::string>{{"externalLHEProducer"}, {"source"}})
      ->setComment(
          "tag(s) to look for LHERunInfoProduct/LHEEventProduct"
          "If they are found, a new one won't be created. Leave this argument "
          "empty if you want to recreate new "
          "products regardless.");
  desc.add<std::vector<edm::InputTag>>("weightProductLabels", std::vector<edm::InputTag>{{""}})
      ->setComment(
          "tag(s) to look for existing GenWeightProduct/GenWeightInfoProducts. "
          "If they are found, a new one won't be created. Leave this argument "
          "empty if you want to recreate new "
          "products regardless.");
  desc.add<bool>("produceLHEEventCopy", false)
      ->setComment("Produce an LHE event record with the weight vector removed.");
  desc.addUntracked<bool>("guessPSWeightIdx", false)->setComment("Guess shower weight indices when labels are missing");
  desc.addUntracked<bool>("debug", false)->setComment("Output debug info");
  desc.addUntracked<bool>("failIfInvalidXML", false)
      ->setComment(
          "Throw exception on any defect in the XML header, without trying the known repairs "
          "(swapped weightgroup tags, HTML escapes, trailing text). If false, the repairs are tried and "
          "a header that still cannot be parsed throws");
  desc.addUntracked<bool>("allowUnassociatedWeights", false)
      ->setComment(
          "Handle weights found in the event that aren't advertised in the "
          "weight header (otherwise throw exception)");
  descriptions.add("lheWeights", desc);
}

DEFINE_FWK_MODULE(LHEWeightProductProducer);
