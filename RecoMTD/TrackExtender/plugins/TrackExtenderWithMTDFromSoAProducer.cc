// TrackExtenderWithMTDFromSoAProducer: converts the result of TrackExtenderWithMTDPortable (one row per input
// track) to the products of the legacy TrackExtenderWithMTD, with the same instance names and keyed on the input
// tracks, so that every downstream module reads them unchanged. With trackClones = true it also writes the legacy
// default products: one output track per input track (same parameters, there is no refit) carrying t0 and beta,
// with a TrackExtra whose hits are the tracker hits of the track plus the chosen MTD hit(s).

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/MtdTrackExtenderSoA/interface/MtdTrackExtenderHostCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackExtra.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DataFormats/TrackerRecHit2D/interface/MTDTrackingRecHit.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHitFwd.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"

class TrackExtenderWithMTDFromSoAProducer : public edm::global::EDProducer<> {
public:
  explicit TrackExtenderWithMTDFromSoAProducer(edm::ParameterSet const& cfg)
      : tracksToken_{consumes(cfg.getParameter<edm::InputTag>("tracksSrc"))},
        soaToken_{consumes(cfg.getParameter<edm::InputTag>("soaSrc"))},
        clones_{cfg.getParameter<bool>("trackClones")} {
    for (auto const& name : kFloatMaps)
      floatTokens_.push_back(produces<edm::ValueMap<float>>(std::string(name)));
    npixBarrelToken_ = produces<edm::ValueMap<int>>("npixBarrel");
    npixEndcapToken_ = produces<edm::ValueMap<int>>("npixEndcap");
    assocToken_ = produces<edm::ValueMap<int>>("generalTrackassoc");
    posToken_ = produces<edm::ValueMap<GlobalPoint>>("generalTrackmtdpos");
    if (clones_) {
      clonesToken_ = produces<reco::TrackCollection>();
      extrasToken_ = produces<reco::TrackExtraCollection>();
      hitsOutToken_ = produces<TrackingRecHitCollection>();
      hitsToken_ = consumes(cfg.getParameter<edm::InputTag>("hitsSrc"));
      topoToken_ = esConsumes();
    }
  }

  void produce(edm::StreamID, edm::Event& ev, edm::EventSetup const& es) const override {
    auto const tracksHandle = ev.getHandle(tracksToken_);
    auto const& tracks = *tracksHandle;
    auto const soa = ev.get(soaToken_).const_view();
    size_t const numTracks = tracks.size();
    if (static_cast<size_t>(soa.metadata().size()) != numTracks)
      throw cms::Exception("TrackExtenderWithMTDFromSoAProducer")
          << "the MTD track extension has " << soa.metadata().size() << " rows for " << numTracks << " tracks";

    std::vector<std::vector<float>> floatValues(kFloatMaps.size(), std::vector<float>(numTracks));
    std::vector<int> npixBarrel(numTracks), npixEndcap(numTracks), assoc(numTracks);
    std::vector<GlobalPoint> mtdPosition(numTracks);
    for (size_t itrack = 0; itrack < numTracks; ++itrack) {
      auto const& track = tracks[itrack];
      auto const result = soa[itrack];
      bool const hasBtlHit = result.btlHit() >= 0, hasEtlHit = result.etlHit1() >= 0;
      float outermostHitPosition;
      if (hasBtlHit || hasEtlHit)
        outermostHitPosition = hasBtlHit ? track.outerRadius() : track.outerZ();
      else
        outermostHitPosition = std::abs(track.eta()) < kMaxAbsEtaBarrel ? track.outerRadius() : track.outerZ();
      // in the order of kFloatMaps
      std::array<float, kFloatMaps.size()> const values = {result.btlChi2(),
                                                           result.etlChi2(),
                                                           result.btlTimeChi2(),
                                                           result.etlTimeChi2(),
                                                           outermostHitPosition,
                                                           static_cast<float>(track.p()),
                                                           result.beta(),
                                                           result.t0(),
                                                           result.sigmat0(),
                                                           result.pathLength(),
                                                           result.tmtd(),
                                                           result.sigmatmtd(),
                                                           result.tofPi(),
                                                           result.tofK(),
                                                           result.tofP(),
                                                           result.sigmaTofPi(),
                                                           result.sigmaTofK(),
                                                           result.sigmaTofP()};
      for (size_t imap = 0; imap < kFloatMaps.size(); ++imap)
        floatValues[imap][itrack] = values[imap];
      npixBarrel[itrack] = track.hitPattern().numberOfValidPixelBarrelHits();
      npixEndcap[itrack] = track.hitPattern().numberOfValidPixelEndcapHits();
      assoc[itrack] = itrack;
      mtdPosition[itrack] = GlobalPoint(result.mtdPosX(), result.mtdPosY(), result.mtdPosZ());
    }
    for (size_t imap = 0; imap < kFloatMaps.size(); ++imap)
      putValueMap(ev, tracksHandle, floatValues[imap], floatTokens_[imap]);
    putValueMap(ev, tracksHandle, npixBarrel, npixBarrelToken_);
    putValueMap(ev, tracksHandle, npixEndcap, npixEndcapToken_);
    putValueMap(ev, tracksHandle, assoc, assocToken_);
    putValueMap(ev, tracksHandle, mtdPosition, posToken_);

    if (clones_)
      putTrackClones(ev, es, tracks, soa);
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("tracksSrc", edm::InputTag("generalTracks"));
    desc.add<edm::InputTag>("soaSrc", edm::InputTag("trackExtenderWithMTDSoA"));
    desc.add<bool>("trackClones", true)
        ->setComment(
            "also write the legacy default products: one track per input track with t0 and beta, its TrackExtra "
            "and hits (tracker hits plus the chosen MTD hits)");
    desc.add<edm::InputTag>("hitsSrc", edm::InputTag("mtdTrackingRecHits"))
        ->setComment("the MTD hits read by TrackExtenderWithMTDPortable, for the track clones");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  void putTrackClones(edm::Event& ev,
                      edm::EventSetup const& es,
                      reco::TrackCollection const& tracks,
                      reco::MtdTrackExtenderSoA::ConstView soa) const {
    auto const& topology = es.getData(topoToken_);
    auto const& mtdHits = ev.get(hitsToken_).data();
    size_t const numTracks = tracks.size();

    // hits: the tracker hits of each track followed by its chosen MTD hits
    auto outHits = std::make_unique<TrackingRecHitCollection>();
    std::vector<std::pair<size_t, size_t>> hitRange(numTracks, {0, 0});
    for (size_t itrack = 0; itrack < numTracks; ++itrack) {
      auto const& track = tracks[itrack];
      if (!track.extra().isAvailable())
        continue;
      auto const result = soa[itrack];
      size_t const first = outHits->size();
      for (auto const& hit : track.recHits())
        outHits->push_back(hit->clone());
      for (int32_t ihit : {result.btlHit(), result.etlHit1(), result.etlHit2()})
        if (ihit >= 0 && static_cast<size_t>(ihit) < mtdHits.size())
          outHits->push_back(mtdHits[ihit].clone());
      hitRange[itrack] = {first, outHits->size() - first};
    }
    auto const hitsHandle = ev.put(hitsOutToken_, std::move(outHits));
    TrackingRecHitRefProd const hitsRefProd(hitsHandle);

    auto out = std::make_unique<reco::TrackCollection>();
    auto extras = std::make_unique<reco::TrackExtraCollection>();
    std::vector<int32_t> extraIndex(numTracks, -1);
    out->reserve(numTracks);
    for (size_t itrack = 0; itrack < numTracks; ++itrack) {
      auto const& track = tracks[itrack];
      auto const result = soa[itrack];
      float const sigmat0 = result.sigmat0();
      out->emplace_back(track.chi2(),
                        track.ndof(),
                        track.referencePoint(),
                        track.momentum(),
                        track.charge(),
                        track.covariance(),
                        track.algo(),
                        reco::TrackBase::undefQuality,
                        result.t0(),
                        result.beta(),
                        sigmat0 > 0.f ? sigmat0 * sigmat0 : kNoCovariance,
                        result.timed() ? result.sigmaBeta() * result.sigmaBeta() : kNoCovariance);
      auto& clone = out->back();
      clone.setQualityMask(track.qualityMask());
      if (!track.extra().isAvailable())
        continue;
      auto const& originalExtra = *track.extra();
      extras->emplace_back(originalExtra.outerPosition(),
                           originalExtra.outerMomentum(),
                           originalExtra.outerOk(),
                           originalExtra.innerPosition(),
                           originalExtra.innerMomentum(),
                           originalExtra.innerOk(),
                           originalExtra.outerStateCovariance(),
                           originalExtra.outerDetId(),
                           originalExtra.innerStateCovariance(),
                           originalExtra.innerDetId(),
                           originalExtra.seedDirection(),
                           originalExtra.seedRef());
      auto const [first, count] = hitRange[itrack];
      extras->back().setHits(hitsRefProd, first, count);
      extraIndex[itrack] = extras->size() - 1;
      for (size_t ihit = first; ihit < first + count; ++ihit)
        clone.appendHitPattern((*hitsHandle)[ihit], topology);
    }
    auto const extrasHandle = ev.put(extrasToken_, std::move(extras));
    for (size_t itrack = 0; itrack < numTracks; ++itrack)
      if (extraIndex[itrack] >= 0)
        (*out)[itrack].setExtra(reco::TrackExtraRef(extrasHandle, extraIndex[itrack]));
    ev.put(clonesToken_, std::move(out));
  }

  template <class T>
  static void putValueMap(edm::Event& ev,
                          edm::Handle<reco::TrackCollection> const& handle,
                          std::vector<T> const& values,
                          edm::EDPutTokenT<edm::ValueMap<T>> const& token) {
    auto out = std::make_unique<edm::ValueMap<T>>();
    typename edm::ValueMap<T>::Filler filler(*out);
    filler.insert(handle, values.begin(), values.end());
    filler.fill();
    ev.put(token, std::move(out));
  }

  // |eta| of the barrel: the outermost hit position of a track without MTD hits is its radius below, its z above
  static constexpr float kMaxAbsEtaBarrel = 1.5f;
  // time covariance of the track clones without an MTD time (as the legacy module)
  static constexpr float kNoCovariance = -1.f;

  // the float ValueMaps of TrackExtenderWithMTD, in the order of the values filled in produce()
  static constexpr std::array<std::string_view, 18> kFloatMaps = {"btlMatchChi2",
                                                                  "etlMatchChi2",
                                                                  "btlMatchTimeChi2",
                                                                  "etlMatchTimeChi2",
                                                                  "generalTrackOutermostHitPosition",
                                                                  "generalTrackp",
                                                                  "generalTrackBeta",
                                                                  "generalTrackt0",
                                                                  "generalTracksigmat0",
                                                                  "generalTrackPathLength",
                                                                  "generalTracktmtd",
                                                                  "generalTracksigmatmtd",
                                                                  "generalTrackTofPi",
                                                                  "generalTrackTofK",
                                                                  "generalTrackTofP",
                                                                  "generalTrackSigmaTofPi",
                                                                  "generalTrackSigmaTofK",
                                                                  "generalTrackSigmaTofP"};

  edm::EDGetTokenT<reco::TrackCollection> const tracksToken_;
  edm::EDGetTokenT<reco::MtdTrackExtenderHostCollection> const soaToken_;
  bool const clones_;
  std::vector<edm::EDPutTokenT<edm::ValueMap<float>>> floatTokens_;
  edm::EDPutTokenT<edm::ValueMap<int>> npixBarrelToken_, npixEndcapToken_, assocToken_;
  edm::EDPutTokenT<edm::ValueMap<GlobalPoint>> posToken_;
  edm::EDPutTokenT<reco::TrackCollection> clonesToken_;
  edm::EDPutTokenT<reco::TrackExtraCollection> extrasToken_;
  edm::EDPutTokenT<TrackingRecHitCollection> hitsOutToken_;
  edm::EDGetTokenT<MTDTrackingDetSetVector> hitsToken_;
  edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topoToken_;
};

DEFINE_FWK_MODULE(TrackExtenderWithMTDFromSoAProducer);
