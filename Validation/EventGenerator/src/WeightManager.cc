#include "Validation/EventGenerator/interface/WeightManager.h"

#include <algorithm>
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/LuminosityBlock.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "DataFormats/Common/interface/Handle.h"
#include "SimDataFormats/GeneratorProducts/interface/HepMCProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/GenEventInfoProduct.h"

using namespace edm;

WeightManager::WeightManager(const ParameterSet& iConfig, edm::ConsumesCollector iC)
    : _useHepMC(iConfig.getParameter<bool>("UseWeightFromHepMC")) {
  if (_useHepMC) {
    _hepmcCollection = iConfig.getParameter<InputTag>("hepmcCollection");
    hepmcCollectionToken_ = iC.consumes<HepMCProduct>(_hepmcCollection);
  } else {
    _genEventInfos = iConfig.getParameter<std::vector<InputTag>>("genEventInfos");
    for (const auto& src : _genEventInfos) {
      genEventInfosTokens_.push_back(iC.consumes<GenEventInfoProduct>(src));
      if (src == edm::InputTag("generator") && slimmedGenToken_.isUninitialized()) {
        slimmedGenToken_ = iC.consumes<GenEventInfoProduct>(edm::InputTag("genWeights"));
        genWeightsToken_ = iC.consumes<GenWeightProduct>(edm::InputTag("genWeights"));
        genWeightInfoToken_ = iC.consumes<GenWeightInfoProduct, edm::LuminosityBlock, edm::TransitionAction::Event>(
            edm::InputTag("genWeights"));
      }
    }
  }
}

double WeightManager::weight(const Event& iEvent) {
  if (_useHepMC) {
    edm::Handle<HepMCProduct> evt;
    iEvent.getByToken(hepmcCollectionToken_, evt);
    const HepMC::GenEvent* myGenEvent = evt->GetEvent();

    double weight = 1.;
    if (!myGenEvent->weights().empty())
      weight = myGenEvent->weights()[0];
    return weight;
  } else {
    double weight = 1.;
    for (unsigned int i = 0; i < genEventInfosTokens_.size(); ++i) {
      edm::Handle<GenEventInfoProduct> info;
      iEvent.getByToken(genEventInfosTokens_[i], info);
      if (!info.isValid() && _genEventInfos[i] == edm::InputTag("generator"))
        iEvent.getByToken(slimmedGenToken_, info);
      weight *= info->weight();
    }
    return weight;
  }
}

std::vector<std::vector<double>> WeightManager::weightsCollection(const Event& iEvent) {
  std::vector<std::vector<double>> weightsCollection;
  for (unsigned int i = 0; i < genEventInfosTokens_.size(); ++i) {
    edm::Handle<GenEventInfoProduct> info;
    iEvent.getByToken(genEventInfosTokens_[i], info);
    if (!info.isValid() && _genEventInfos[i] == edm::InputTag("generator")) {
      auto weights = iEvent.get(genWeightsToken_)
                         .generatorWeightsInInputOrder(iEvent.getLuminosityBlock().get(genWeightInfoToken_));
      if (weights.empty())
        weights = iEvent.get(slimmedGenToken_).weights();
      weightsCollection.push_back(std::move(weights));
    } else {
      weightsCollection.push_back(info->weights());
    }
  }

  return weightsCollection;
}
