// TrackExtenderWithMTDPortable: the MTD track extension of TrackExtenderWithMTD (matching of the tracks to the
// MTD hits and their timing), without the track refit, with Alpaka.
//
// - consumes the reco::Tracks and the MTD tracking rechits;
// - fills the input tables on the host (MtdTrackExtenderInputPacker) and moves them to the device; the BTL
//   navigation tables come from the event setup (MTDNavigationESProducer), copied to the device once per geometry;
// - runs the kernels (runMtdTrackExtender: best hit per MTD layer, then path length, time of flight and t0);
// - produces a device collection with one row per input track (reco::MtdTrackExtenderDeviceCollection, transient),
//   converted to the products of the legacy TrackExtenderWithMTD by TrackExtenderWithMTDFromSoAProducer.

#include <utility>

#include "CondFormats/MTDObjects/interface/MTDNavigationHost.h"
#include "CondFormats/MTDObjects/interface/alpaka/MTDNavigationDevice.h"
#include "DataFormats/MtdTrackExtenderSoA/interface/alpaka/MtdTrackExtenderDeviceCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/MTDTrackingRecHit.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GlobalTrackingGeometry.h"
#include "Geometry/Records/interface/GlobalTrackingGeometryRecord.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/moveToDeviceAsync.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoMTD/Records/interface/MTDRecoGeometryRecord.h"

#include "MtdTrackExtenderAlgo.h"
#include "MtdTrackExtenderInputPacker.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class TrackExtenderWithMTDPortable : public global::EDProducer<> {
  public:
    explicit TrackExtenderWithMTDPortable(edm::ParameterSet const& cfg)
        : global::EDProducer<>(cfg),
          tracksToken_{consumes(cfg.getParameter<edm::InputTag>("tracksSrc"))},
          hitsToken_{consumes(cfg.getParameter<edm::InputTag>("hitsSrc"))},
          geomToken_{esConsumes()},
          fieldToken_{esConsumes()},
          navigationHostToken_{esConsumes()},
          navigationToken_{esConsumes()},
          putToken_{produces()},
          cuts_{cuts(cfg.getParameterSet("MTDHitMatcher"), cfg.getParameter<bool>("pathErrorInSigmaTof"))} {}

    void produce(edm::StreamID, device::Event& ev, device::EventSetup const& es) const override {
      auto const& tracks = ev.get(tracksToken_);
      auto const& hits = ev.get(hitsToken_);
      auto& queue = ev.queue();
      mtdtrackextender::MtdTrackExtenderInputPacker packer(cuts_, es.getData(navigationHostToken_));

      ::mtdtrackextender::TrackInHost tHost(queue, tracks.size());
      auto const& geometry = es.getData(geomToken_);
      packer.fillTracks(tracks, es.getData(fieldToken_), geometry, tHost.view());
      int32_t const nHits = packer.prepareHits(hits, geometry);
      ::mtdtrackextender::HitInHost hHost(queue, nHits);
      ::mtdtrackextender::CellHost cHost(queue, packer.numCells() + 1);
      packer.fillHits(hits, hHost.view(), cHost.view());

      // to the device (no copies on a host backend) and run
      auto const tDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(tHost));
      auto const hDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(hHost));
      auto const cDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(cHost));
      ev.emplace(putToken_,
                 mtdtrackextender::runMtdTrackExtender(
                     queue, packer.params(), tDev, hDev, cDev, es.getData(navigationToken_)));
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("tracksSrc", edm::InputTag("generalTracks"));
      desc.add<edm::InputTag>("hitsSrc", edm::InputTag("mtdTrackingRecHits"));
      edm::ParameterSetDescription matcher;  // same names and defaults as the MTDHitMatcher PSet of TrackExtenderWithMTD
      matcher.add<double>("estimatorMaxChi2", 500.);
      matcher.add<double>("estimatorMaxNSigma", 10.);
      matcher.add<double>("btlChi2Cut", 50.);
      matcher.add<double>("btlTimeChi2Cut", 10.);
      matcher.add<double>("etlChi2Cut", 50.);
      matcher.add<double>("etlTimeChi2Cut", 10.);
      matcher.add<double>("bsTimeSpread", 0.2);
      desc.add<edm::ParameterSetDescription>("MTDHitMatcher", matcher);
      desc.add<bool>("pathErrorInSigmaTof", false)
          ->setComment("add the error of the path from the outer tracker state to the MTD hit to sigma(TOF)");
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    static ::mtdtrackextender::MatchParams cuts(edm::ParameterSet const& matcher, bool pathErrorInSigmaTof) {
      ::mtdtrackextender::MatchParams params{};
      params.btlChi2Cut = matcher.getParameter<double>("btlChi2Cut");
      params.btlTimeChi2Cut = matcher.getParameter<double>("btlTimeChi2Cut");
      params.etlChi2Cut = matcher.getParameter<double>("etlChi2Cut");
      params.etlTimeChi2Cut = matcher.getParameter<double>("etlTimeChi2Cut");
      params.estimatorMaxChi2 = matcher.getParameter<double>("estimatorMaxChi2");
      params.nSigmaWindow = matcher.getParameter<double>("estimatorMaxNSigma");
      params.bsTimeSpread = matcher.getParameter<double>("bsTimeSpread");
      params.pathErrorInSigmaTof = pathErrorInSigmaTof;
      return params;
    }

    edm::EDGetTokenT<::reco::TrackCollection> const tracksToken_;
    edm::EDGetTokenT<MTDTrackingDetSetVector> const hitsToken_;
    edm::ESGetToken<GlobalTrackingGeometry, GlobalTrackingGeometryRecord> const geomToken_;
    edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> const fieldToken_;
    // the MTD navigation: on the host for the packer (DetId lookup, layer parameters), on the device for the kernels
    edm::ESGetToken<MTDNavigationHost, MTDRecoGeometryRecord> const navigationHostToken_;
    device::ESGetToken<MTDNavigationDevice, MTDRecoGeometryRecord> const navigationToken_;
    device::EDPutToken<reco::MtdTrackExtenderDeviceCollection> const putToken_;
    ::mtdtrackextender::MatchParams const cuts_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(TrackExtenderWithMTDPortable);
