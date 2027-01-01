// Writes a small event for the TICLCandidateValidator test: candidates with their tracksters in the merged tracksters
// or in a second trackster product, sim candidates, and the associator maps.

#include <memory>
#include <vector>

#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "SimDataFormats/Associations/interface/TICLAssociationMap.h"

namespace {
  using TracksterToTracksterMap = ticl::
      TICLAssociationMap<ticl::mapWithSharedEnergyAndScore, std::vector<ticl::Trackster>, std::vector<ticl::Trackster>>;

  reco::Track makeTrack(double px) {
    return reco::Track(
        10., 10., reco::TrackBase::Point(), reco::TrackBase::Vector(px, 0., 5.), 1, reco::TrackBase::CovarianceMatrix());
  }

  TICLCandidate makeCandidate(edm::Ptr<reco::Track> const& track,
                              edm::Ptr<ticl::Trackster> const& trackster,
                              int pdgId,
                              int charge,
                              float rawEnergy) {
    TICLCandidate cand(track, trackster);
    cand.setPdgId(pdgId);
    cand.setCharge(charge);
    cand.setRawEnergy(rawEnergy);
    cand.setP4(math::XYZTLorentzVector(5., 0., 5., rawEnergy));
    return cand;
  }
}  // namespace

class TICLCandidateValidatorTestProducer : public edm::global::EDProducer<> {
public:
  explicit TICLCandidateValidatorTestProducer(edm::ParameterSet const& config)
      : mapsOnOwnTracksters_(config.getParameter<bool>("mapsOnOwnTracksters")) {
    produces<std::vector<reco::Track>>();
    produces<std::vector<reco::Track>>("other");
    produces<std::vector<ticl::Trackster>>();
    produces<std::vector<ticl::Trackster>>("own");
    produces<std::vector<ticl::Trackster>>("simFromCPs");
    produces<std::vector<TICLCandidate>>();
    produces<std::vector<TICLCandidate>>("sim");
    produces<TracksterToTracksterMap>("recoToSim");
    produces<TracksterToTracksterMap>("simToReco");
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<bool>("mapsOnOwnTracksters", false)->setComment("The associator maps index the second trackster product");
    descriptions.addWithDefaultLabel(desc);
  }

  void produce(edm::StreamID, edm::Event& event, edm::EventSetup const&) const override {
    auto tracks_h = event.put(std::make_unique<std::vector<reco::Track>>(
        std::vector<reco::Track>{makeTrack(5.), makeTrack(4.), makeTrack(3.)}));
    event.put(std::make_unique<std::vector<reco::Track>>(std::vector<reco::Track>{makeTrack(5.)}), "other");
    auto merged_h = event.put(std::make_unique<std::vector<ticl::Trackster>>(2));
    auto own_h = event.put(std::make_unique<std::vector<ticl::Trackster>>(1), "own");
    auto simFromCPs_h = event.put(std::make_unique<std::vector<ticl::Trackster>>(2), "simFromCPs");

    // Candidate 0: a charged pion in the merged tracksters. Candidate 1: a photon in the merged tracksters.
    // Candidate 2: a charged pion whose trackster is in the second product.
    auto candidates = std::make_unique<std::vector<TICLCandidate>>();
    candidates->push_back(
        makeCandidate(edm::Ptr<reco::Track>(tracks_h, 0), edm::Ptr<ticl::Trackster>(merged_h, 0), 211, 1, 10.f));
    candidates->push_back(makeCandidate(edm::Ptr<reco::Track>(), edm::Ptr<ticl::Trackster>(merged_h, 1), 22, 0, 20.f));
    candidates->push_back(
        makeCandidate(edm::Ptr<reco::Track>(tracks_h, 1), edm::Ptr<ticl::Trackster>(own_h, 0), 211, 1, 30.f));
    event.put(std::move(candidates));

    // Sim candidate 0 is the charged pion of track 0, sim candidate 1 is the photon.
    auto simCandidates = std::make_unique<std::vector<TICLCandidate>>();
    simCandidates->push_back(
        makeCandidate(edm::Ptr<reco::Track>(tracks_h, 0), edm::Ptr<ticl::Trackster>(simFromCPs_h, 0), 211, 1, 10.f));
    simCandidates->push_back(
        makeCandidate(edm::Ptr<reco::Track>(), edm::Ptr<ticl::Trackster>(simFromCPs_h, 1), 22, 0, 20.f));
    event.put(std::move(simCandidates), "sim");

    edm::RefProd<std::vector<ticl::Trackster>> const recoTracksters =
        mapsOnOwnTracksters_ ? edm::RefProd<std::vector<ticl::Trackster>>(own_h)
                             : edm::RefProd<std::vector<ticl::Trackster>>(merged_h);
    edm::RefProd<std::vector<ticl::Trackster>> const simTracksters(simFromCPs_h);
    auto recoToSim = std::make_unique<TracksterToTracksterMap>(recoTracksters, simTracksters, event);
    auto simToReco = std::make_unique<TracksterToTracksterMap>(simTracksters, recoTracksters, event);
    if (!mapsOnOwnTracksters_) {
      for (unsigned int i = 0; i < 2; ++i) {
        recoToSim->insert(i, i, 9.f, 0.1f);
        simToReco->insert(i, i, 9.f, 0.1f);
      }
    }
    event.put(std::move(recoToSim), "recoToSim");
    event.put(std::move(simToReco), "simToReco");
  }

private:
  const bool mapsOnOwnTracksters_;
};

DEFINE_FWK_MODULE(TICLCandidateValidatorTestProducer);
