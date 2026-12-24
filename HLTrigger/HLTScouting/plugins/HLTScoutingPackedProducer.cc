// Tracks and PF candidates of the scouting format, in the packed layout:
//  - one hlt::ScoutingPackedTrack per general track, with reduced-precision members and,
//    folded in, the PF candidate built on the track;
//  - one hlt::ScoutingCandidate for every other PF candidate (the neutrals, and the few
//    charged ones that are not stored on a general track);
//  - the beam spot position, once per event, to which the impact parameters refer.
// What is dropped and which precision is kept, with respect to the hltGeneralTrack and
// hltPFCandidate tables of HLT-NANO, is listed in ScoutingPackedTrack.h.

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Math/interface/libminifloat.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/HLTScouting/interface/ScoutingBeamSpot.h"
#include "DataFormats/HLTScouting/interface/ScoutingCandidate.h"
#include "DataFormats/HLTScouting/interface/ScoutingPackedTrack.h"
#include "DataFormats/HLTScouting/interface/ScoutingPacking.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "HLTrigger/HLTScouting/plugins/candidateOnTrack.h"

#include <limits>
#include <memory>
#include <vector>

class HLTScoutingPackedProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingPackedProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("tracks"))),
        beamSpot_(consumes(ps.getParameter<edm::InputTag>("beamSpot"))),
        cands_(consumes(ps.getParameter<edm::InputTag>("candidates"))),
        maxDirectionDiff_(ps.getParameter<double>("maxDirectionDiff")) {
    produces<std::vector<hlt::ScoutingPackedTrack>>();
    produces<std::vector<hlt::ScoutingCandidate>>();
    produces<hlt::ScoutingBeamSpot>();
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto packed = std::make_unique<std::vector<hlt::ScoutingPackedTrack>>();
    auto others = std::make_unique<std::vector<hlt::ScoutingCandidate>>();
    auto beamSpot = std::make_unique<hlt::ScoutingBeamSpot>();
    auto tracks = ev.getHandle(tracks_);
    auto bs = ev.getHandle(beamSpot_);
    auto cands = ev.getHandle(cands_);
    const size_t nTracks = tracks.isValid() ? tracks->size() : 0;

    // the candidate of each track, if any
    std::vector<int> candOfTrack(nTracks, -1);
    if (cands.isValid()) {
      hlt::CandidatesOnTrack on;
      if (tracks.isValid())
        on = hlt::candidatesOnTrack(*cands, *tracks, tracks.id(), maxDirectionDiff_);
      else
        on.track.assign(cands->size(), -1);
      for (size_t ic = 0; ic < cands->size(); ++ic) {
        auto const& c = (*cands)[ic];
        if (on.track[ic] >= 0) {
          candOfTrack[on.track[ic]] = ic;
        } else {
          hlt::ScoutingCandidate o;
          o.pt = red(c.pt(), 12);
          o.phi = red(c.phi(), 12);
          o.eta = red(c.eta(), 12);
          o.pdgId = c.pdgId();
          others->push_back(o);
        }
      }
      if (on.offDirection or on.shared or on.notStorable)
        LogDebug("HLTScoutingPackedProducer")
            << on.offDirection << " candidates with a direction different from the one of their track by more than "
            << maxDirectionDiff_ << ", " << on.shared << " on a track already taken by another candidate and "
            << on.notStorable << " that cannot be stored on a track: stored with their own kinematics";
    }

    // without a beam spot the impact parameters are not defined
    const float nan = std::numeric_limits<float>::quiet_NaN();
    math::XYZPoint point(nan, nan, nan);
    beamSpot->x0 = beamSpot->y0 = beamSpot->z0 = nan;
    if (bs.isValid()) {
      beamSpot->x0 = bs->x0();
      beamSpot->y0 = bs->y0();
      beamSpot->z0 = bs->z0();
      point = math::XYZPoint(bs->x0(), bs->y0(), bs->z0());
    }
    packed->reserve(nTracks);
    for (size_t it = 0; it < nTracks; ++it) {
      auto const& t = (*tracks)[it];
      hlt::ScoutingPackedTrack o;
      o.pt = red(t.pt(), 12);
      o.eta = red(t.eta(), 16);
      o.phi = red(t.phi(), 16);
      o.dxyBS = red(t.dxy(point), 12);
      o.dzBS = red(t.dz(point), 16);
      o.normChi2Packed = hlt::packing::packNormChi2(t.normalizedChi2());
      o.ndof = hlt::packing::packCount(t.ndof());
      o.charge = t.charge();
      o.nPixelHits = t.hitPattern().numberOfValidPixelHits();
      o.nTrkLays = t.hitPattern().trackerLayersWithMeasurement();
      if (candOfTrack[it] >= 0) {
        auto const& c = (*cands)[candOfTrack[it]];
        o.pdgId = c.pdgId();
        // exactly 1 when PF uses the track momentum, as for most candidates: the candidate pt is
        // then the stored track pt. Otherwise with respect to the stored (rounded) track pt, so
        // that ptRatio * pt is the candidate pt within the 12-bit rounding of the ratio.
        const float cpt = c.pt();
        o.ptRatio = cpt == static_cast<float>(t.pt()) ? 1.f : red(cpt / o.pt, 12);
      }
      packed->push_back(o);
    }
    ev.put(std::move(packed));
    ev.put(std::move(others));
    ev.put(std::move(beamSpot));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("tracks", edm::InputTag("hltGeneralTracks"))
        ->setComment("the tracks to store; a candidate is folded into its track only if it refers to this collection");
    desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"));
    desc.add<edm::InputTag>("candidates", edm::InputTag("hltParticleFlowTmp"));
    desc.add<double>("maxDirectionDiff", 1e-3)
        ->setComment(
            "a candidate whose eta or phi differ from those of its track by more than this is stored with its "
            "own kinematics");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  static float red(float v, int bits) { return MiniFloatConverter::reduceMantissaToNbitsRounding(v, bits); }

  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_;
  const edm::EDGetTokenT<reco::BeamSpot> beamSpot_;
  const edm::EDGetTokenT<reco::PFCandidateCollection> cands_;
  const double maxDirectionDiff_;
};

DEFINE_FWK_MODULE(HLTScoutingPackedProducer);
