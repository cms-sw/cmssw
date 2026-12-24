// Writes a small event for the TICLCandidateExtraTableProducer test: one candidate in the configured tracksters and
// one candidate whose trackster, with a track, is in a second trackster product.

#include <memory>
#include <vector>

#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackExtra.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

class TICLCandidateNanoTestProducer : public edm::global::EDProducer<> {
public:
  explicit TICLCandidateNanoTestProducer(edm::ParameterSet const&) {
    produces<reco::TrackExtraCollection>();
    produces<std::vector<reco::Track>>();
    produces<std::vector<ticl::Trackster>>();
    produces<std::vector<ticl::Trackster>>("own");
    produces<std::vector<TICLCandidate>>();
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    descriptions.addWithDefaultLabel(edm::ParameterSetDescription());
  }

  void produce(edm::StreamID, edm::Event& event, edm::EventSetup const&) const override {
    // One track that leaves the tracker towards the positive HGCAL endcap.
    reco::TrackBase::Point const outerPosition(30., 0., 270.);
    reco::TrackBase::Vector const momentum(2., 0., 18.);
    reco::TrackExtra::CovarianceMatrix const covariance;
    auto extras = std::make_unique<reco::TrackExtraCollection>();
    extras->emplace_back(outerPosition,
                         momentum,
                         true,
                         reco::TrackBase::Point(),
                         momentum,
                         true,
                         covariance,
                         0,
                         covariance,
                         0,
                         alongMomentum);
    auto const extraRefProd = event.getRefBeforePut<reco::TrackExtraCollection>();
    auto tracks = std::make_unique<std::vector<reco::Track>>();
    tracks->emplace_back(10., 10., reco::TrackBase::Point(), momentum, 1, reco::TrackBase::CovarianceMatrix());
    tracks->back().setExtra(reco::TrackExtraRef(extraRefProd, 0));
    event.put(std::move(extras));
    auto tracks_h = event.put(std::move(tracks));

    // The configured tracksters have no track. The trackster of the second product has track 0.
    auto configured_h = event.put(std::make_unique<std::vector<ticl::Trackster>>(2));
    auto own = std::make_unique<std::vector<ticl::Trackster>>(1);
    own->front().addTrackIdx(0);
    auto own_h = event.put(std::move(own), "own");

    auto candidates = std::make_unique<std::vector<TICLCandidate>>();
    candidates->emplace_back(edm::Ptr<ticl::Trackster>(configured_h, 1));
    candidates->emplace_back(edm::Ptr<reco::Track>(tracks_h, 0), edm::Ptr<ticl::Trackster>(own_h, 0));
    event.put(std::move(candidates));
  }
};

DEFINE_FWK_MODULE(TICLCandidateNanoTestProducer);
