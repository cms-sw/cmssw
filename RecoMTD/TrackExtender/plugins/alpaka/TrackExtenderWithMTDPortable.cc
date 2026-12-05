// TrackExtenderWithMTDPortable: the MTD track extension of TrackExtenderWithMTD (matching of the tracks to the
// MTD hits and their timing), without the track refit, with Alpaka.
//
// - consumes the reco::Tracks and the MTD tracking rechits;
// - fills the input tables on the host (MtdTrackExtenderInputPacker) and moves them to the device;
// - runs the kernels (runMtdTrackExtender: best hit per MTD layer, then path length, time of flight and t0);
// - produces a device collection with one row per input track (reco::MtdTrackExtenderDeviceCollection, transient),
//   converted to the products of the legacy TrackExtenderWithMTD by TrackExtenderWithMTDFromSoAProducer.

#include <utility>

#include "DataFormats/MtdTrackExtenderSoA/interface/alpaka/MtdTrackExtenderDeviceCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/MTDTrackingRecHit.h"
#include "FWCore/Framework/interface/ESWatcher.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GlobalTrackingGeometry.h"
#include "Geometry/Records/interface/GlobalTrackingGeometryRecord.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/moveToDeviceAsync.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoMTD/DetLayers/interface/MTDDetLayerGeometry.h"
#include "RecoMTD/Records/interface/MTDRecoGeometryRecord.h"

#include "MtdTrackExtenderAlgo.h"
#include "MtdTrackExtenderCellGrid.h"
#include "MtdTrackExtenderInputPacker.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class TrackExtenderWithMTDPortable : public stream::EDProducer<> {
  public:
    explicit TrackExtenderWithMTDPortable(edm::ParameterSet const& cfg)
        : stream::EDProducer<>(cfg),
          tracksToken_{consumes(cfg.getParameter<edm::InputTag>("tracksSrc"))},
          hitsToken_{consumes(cfg.getParameter<edm::InputTag>("hitsSrc"))},
          geomToken_{esConsumes()},
          fieldToken_{esConsumes()},
          layersToken_{esConsumes()},
          putToken_{produces()},
          packer_{cuts(cfg.getParameterSet("MTDHitMatcher"))} {}

    void produce(device::Event& ev, device::EventSetup const& es) override {
      auto const& tracks = ev.get(tracksToken_);
      auto const& hits = ev.get(hitsToken_);
      auto& queue = ev.queue();
      if (layersWatcher_.check(es))
        packer_.setBtlNavigation(es.getData(layersToken_));

      ::mtdtrackextender::TrackInHost tHost(queue, tracks.size());
      packer_.fillTracks(tracks, es.getData(fieldToken_), tHost.view());
      int32_t const nHits = packer_.prepareHits(hits, es.getData(geomToken_));
      ::mtdtrackextender::HitInHost hHost(queue, nHits);
      ::mtdtrackextender::CellHost cHost(queue, ::mtdtrackextender::CellGrid::kNumCells + 1);
      packer_.fillHits(hits, hHost.view(), cHost.view());

      // to the device (no copies on a host backend) and run
      auto const tDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(tHost));
      auto const hDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(hHost));
      auto const cDev = cms::alpakatools::moveToDeviceAsync(queue, std::move(cHost));
      auto const& rodHost = packer_.btlRods();
      auto const& modHost = packer_.btlModules();
      mtdtrackextender::PlaneDevice rodDev(queue, rodHost.view().metadata().size());
      mtdtrackextender::PlaneDevice modDev(queue, modHost.view().metadata().size());
      alpaka::memcpy(queue, rodDev.buffer(), rodHost.const_buffer());
      alpaka::memcpy(queue, modDev.buffer(), modHost.const_buffer());
      ev.emplace(putToken_,
                 mtdtrackextender::runMtdTrackExtender(queue, packer_.params(), tDev, hDev, cDev, rodDev, modDev));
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
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    static ::mtdtrackextender::MatchParams cuts(edm::ParameterSet const& matcher) {
      ::mtdtrackextender::MatchParams params{};
      params.btlChi2Cut = matcher.getParameter<double>("btlChi2Cut");
      params.btlTimeChi2Cut = matcher.getParameter<double>("btlTimeChi2Cut");
      params.etlChi2Cut = matcher.getParameter<double>("etlChi2Cut");
      params.etlTimeChi2Cut = matcher.getParameter<double>("etlTimeChi2Cut");
      params.estimatorMaxChi2 = matcher.getParameter<double>("estimatorMaxChi2");
      params.nSigmaWindow = matcher.getParameter<double>("estimatorMaxNSigma");
      params.bsTimeSpread = matcher.getParameter<double>("bsTimeSpread");
      return params;
    }

    edm::EDGetTokenT<::reco::TrackCollection> const tracksToken_;
    edm::EDGetTokenT<MTDTrackingDetSetVector> const hitsToken_;
    edm::ESGetToken<GlobalTrackingGeometry, GlobalTrackingGeometryRecord> const geomToken_;
    edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> const fieldToken_;
    edm::ESGetToken<MTDDetLayerGeometry, MTDRecoGeometryRecord> const layersToken_;
    device::EDPutToken<reco::MtdTrackExtenderDeviceCollection> const putToken_;

    // the BTL navigation tables are rebuilt only when the MTD reconstruction geometry changes
    edm::ESWatcher<MTDRecoGeometryRecord> layersWatcher_;
    mtdtrackextender::MtdTrackExtenderInputPacker packer_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(TrackExtenderWithMTDPortable);
