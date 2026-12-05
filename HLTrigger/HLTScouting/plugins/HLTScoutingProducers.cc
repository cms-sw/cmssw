// Producers of the EDM scouting objects that mirror a table of HLT-NANO one to one.
// Each producer reads the same input collection as the corresponding HLT-NANO table
// producer (HLTrigger/NGTScouting) and stores the same quantities with the same types
// and the same mantissa reduction. No PAT involved.

#include "CommonTools/Utils/interface/StringCutObjectSelector.h"
#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Candidate/interface/VertexCompositePtrCandidate.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/GsfTrackReco/interface/GsfTrack.h"
#include "DataFormats/GsfTrackReco/interface/GsfTrackFwd.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/Math/interface/libminifloat.h"
#include "DataFormats/HLTScouting/interface/ScoutingElectron.h"
#include "DataFormats/HLTScouting/interface/ScoutingGsfTrack.h"
#include "DataFormats/HLTScouting/interface/ScoutingMET.h"
#include "DataFormats/HLTScouting/interface/ScoutingMuon.h"
#include "DataFormats/HLTScouting/interface/ScoutingPFJet.h"
#include "DataFormats/HLTScouting/interface/ScoutingPhoton.h"
#include "DataFormats/HLTScouting/interface/ScoutingSecondaryVertex.h"
#include "DataFormats/HLTScouting/interface/ScoutingVertex.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/Scouting/interface/Run3ScoutingElectron.h"
#include "DataFormats/Scouting/interface/Run3ScoutingPhoton.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "RecoVertex/VertexPrimitives/interface/ConvertToFromReco.h"
#include "RecoVertex/VertexPrimitives/interface/VertexState.h"
#include "RecoVertex/VertexTools/interface/VertexDistance3D.h"
#include "RecoVertex/VertexTools/interface/VertexDistanceXY.h"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {
  // same reduction as nanoaod::FlatTable::addColumn<float>(..., precision)
  inline float red(float v, int bits) {
    return bits > 0 ? MiniFloatConverter::reduceMantissaToNbitsRounding(v, bits) : v;
  }
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
}  // namespace

// ---------------------------------------------------------------------------------
// Muons: mirrors hltMuonTable
// ---------------------------------------------------------------------------------
class HLTPhase2ScoutingMuonProducer : public edm::global::EDProducer<> {
public:
  explicit HLTPhase2ScoutingMuonProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("src"))) {
    produces<std::vector<hlt::ScoutingMuon>>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<std::vector<hlt::ScoutingMuon>>();
    auto tracks = ev.getHandle(tracks_);
    if (tracks.isValid()) {
      for (auto const& t : *tracks) {
        hlt::ScoutingMuon o;
        o.pt = t.pt();
        o.eta = t.eta();
        o.phi = t.phi();
        o.dXY = t.dxy();
        o.dZ = t.dz();
        o.t0 = t.t0();
        o.nPixelHits = t.hitPattern().numberOfValidPixelHits();
        o.nTrkLays = t.hitPattern().trackerLayersWithMeasurement();
        o.nMuHits = t.hitPattern().numberOfValidMuonHits();
        out->push_back(o);
      }
    }
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltPhase2L3MuonIdTracks"));
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_;
};

// ---------------------------------------------------------------------------------
// GSF tracks: mirrors hltGsfTracksUnseededTable
// ---------------------------------------------------------------------------------
class HLTScoutingGsfTrackProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingGsfTrackProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("src"))) {
    produces<std::vector<hlt::ScoutingGsfTrack>>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<std::vector<hlt::ScoutingGsfTrack>>();
    auto tracks = ev.getHandle(tracks_);
    if (tracks.isValid()) {
      for (auto const& t : *tracks) {
        hlt::ScoutingGsfTrack o;
        o.pt = t.pt();
        o.p = t.p();
        o.eta = t.eta();
        o.phi = t.phi();
        o.charge = t.charge();
        o.vx = t.vx();
        o.vy = t.vy();
        o.vz = t.vz();
        o.nhits = t.recHitsSize();
        o.ptMode = t.ptMode();
        o.ptModeError = t.ptModeError();
        o.pxMode = t.pxMode();
        o.pyMode = t.pyMode();
        o.pzMode = t.pzMode();
        o.pMode = t.pMode();
        o.etaMode = t.etaMode();
        o.etaModeError = t.etaModeError();
        o.phiMode = t.phiMode();
        o.phiModeError = t.phiModeError();
        o.chargeMode = t.chargeMode();
        o.lambdaMode = t.lambdaMode();
        o.lambdaModeError = t.lambdaModeError();
        o.thetaMode = t.thetaMode();
        o.thetaModeError = t.thetaModeError();
        o.qoverpMode = t.qoverpMode();
        o.qoverpModeError = t.qoverpModeError();
        out->push_back(o);
      }
    }
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltEgammaGsfTracksUnseeded"));
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<reco::GsfTrackCollection> tracks_;
};

// ---------------------------------------------------------------------------------
// Photons and electrons: mirror hltPhotonTable and hltElectronTable, which read the
// Run3Scouting objects made by hltEgammaPacker
// ---------------------------------------------------------------------------------
class HLTPhase2ScoutingEgammaProducer : public edm::global::EDProducer<> {
public:
  explicit HLTPhase2ScoutingEgammaProducer(const edm::ParameterSet& ps)
      : photons_(consumes(ps.getParameter<edm::InputTag>("src"))),
        electrons_(consumes(ps.getParameter<edm::InputTag>("src"))) {
    produces<std::vector<hlt::ScoutingPhoton>>();
    produces<std::vector<hlt::ScoutingElectron>>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    static constexpr int kBits = 10;
    auto phoOut = std::make_unique<std::vector<hlt::ScoutingPhoton>>();
    auto eleOut = std::make_unique<std::vector<hlt::ScoutingElectron>>();
    auto photons = ev.getHandle(photons_);
    auto electrons = ev.getHandle(electrons_);
    if (photons.isValid()) {
      for (auto const& p : *photons) {
        hlt::ScoutingPhoton o;
        o.pt = red(p.pt(), kBits);
        o.eta = red(p.eta(), kBits);
        o.phi = red(p.phi(), kBits);
        o.m = red(p.m(), kBits);
        o.sigmaIetaIeta = red(p.sigmaIetaIeta(), kBits);
        o.hOverE = red(p.hOverE(), kBits);
        o.ecalIso = red(p.ecalIso(), kBits);
        o.hcalIso = red(p.hcalIso(), kBits);
        o.r9 = red(p.r9(), kBits);
        o.sMin = red(p.sMin(), kBits);
        o.sMaj = red(p.sMaj(), kBits);
        o.seedId = p.seedId();
        phoOut->push_back(o);
      }
    }
    if (electrons.isValid()) {
      for (auto const& e : *electrons) {
        hlt::ScoutingElectron o;
        o.pt = red(e.pt(), kBits);
        o.eta = red(e.eta(), kBits);
        o.phi = red(e.phi(), kBits);
        o.m = red(e.m(), kBits);
        o.dEtaIn = red(e.dEtaIn(), kBits);
        o.dPhiIn = red(e.dPhiIn(), kBits);
        o.sigmaIetaIeta = red(e.sigmaIetaIeta(), kBits);
        o.hOverE = red(e.hOverE(), kBits);
        o.ooEMOop = red(e.ooEMOop(), kBits);
        o.missingHits = e.missingHits();
        o.ecalIso = red(e.ecalIso(), kBits);
        o.hcalIso = red(e.hcalIso(), kBits);
        o.trackIso = red(e.trackIso(), kBits);
        o.r9 = red(e.r9(), kBits);
        o.sMin = red(e.sMin(), kBits);
        o.sMaj = red(e.sMaj(), kBits);
        o.seedId = e.seedId();
        eleOut->push_back(o);
      }
    }
    ev.put(std::move(phoOut));
    ev.put(std::move(eleOut));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltEgammaPacker"))
        ->setComment("Run3ScoutingPhoton and Run3ScoutingElectron collections");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<Run3ScoutingPhoton>> photons_;
  const edm::EDGetTokenT<std::vector<Run3ScoutingElectron>> electrons_;
};

// ---------------------------------------------------------------------------------
// Jets: mirrors hltJetTable
// ---------------------------------------------------------------------------------
class HLTScoutingPFJetProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingPFJetProducer(const edm::ParameterSet& ps)
      : jets_(consumes(ps.getParameter<edm::InputTag>("src"))) {
    auto const& tags = ps.getParameter<std::vector<edm::InputTag>>("taggers");
    if (tags.size() != kNTags)
      throw cms::Exception("Configuration") << "expected " << kNTags << " tagger value maps";
    for (unsigned int i = 0; i < kNTags; ++i)
      tags_[i] = consumes(tags[i]);
    produces<std::vector<hlt::ScoutingPFJet>>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<std::vector<hlt::ScoutingPFJet>>();
    auto jets = ev.getHandle(jets_);
    std::array<edm::Handle<edm::ValueMap<float>>, kNTags> maps;
    for (unsigned int i = 0; i < kNTags; ++i)
      maps[i] = ev.getHandle(tags_[i]);
    if (jets.isValid()) {
      for (unsigned int ij = 0, n = jets->size(); ij < n; ++ij) {
        auto const& j = (*jets)[ij];
        auto ptr = jets->ptrAt(ij);
        hlt::ScoutingPFJet o;
        o.pt = j.pt();
        o.phi = red(j.phi(), 12);
        o.eta = red(j.eta(), 12);
        o.mass = red(j.mass(), 10);
        o.area = red(j.jetArea(), 10);
        // the table computes these with the string parser, i.e. in double precision
        const double chH = j.chargedHadronEnergy(), neH = j.neutralHadronEnergy(), pho = j.photonEnergy(),
                     ele = j.electronEnergy(), mu = j.muonEnergy();
        const double sum = chH + neH + pho + ele + mu;
        o.chHEF = red(chH / sum, 6);
        o.neHEF = red(neH / sum, 6);
        o.chEmEF = red((ele + mu) / sum, 6);
        o.neEmEF = red(pho / sum, 6);
        o.muEF = red(mu / sum, 6);
        o.nCh = j.chargedHadronMultiplicity();
        o.nNh = j.neutralHadronMultiplicity();
        o.nMuons = j.muonMultiplicity();
        o.nElectrons = j.electronMultiplicity();
        o.nPhotons = j.photonMultiplicity();
        o.nConstituents = j.numberOfDaughters();
        std::array<float, kNTags> v{};
        for (unsigned int i = 0; i < kNTags; ++i)
          v[i] = maps[i].isValid() ? red((*maps[i])[ptr], 10) : 0.f;  // 0 is what the table stores if the map is absent
        o.DeepFlavour_prob_b = v[0];
        o.DeepFlavour_prob_bb = v[1];
        o.DeepFlavour_prob_c = v[2];
        o.DeepFlavour_prob_uds = v[3];
        o.DeepFlavour_prob_g = v[4];
        o.DeepFlavour_prob_lepb = v[5];
        o.ParT_prob_b = v[6];
        o.ParT_prob_c = v[7];
        o.ParT_prob_uds = v[8];
        o.ParT_prob_g = v[9];
        o.ParT_prob_taup = v[10];
        o.ParT_prob_taum = v[11];
        o.ParT_TauvsAll = v[12];
        out->push_back(o);
      }
    }
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltAK4PFPuppiJets"));
    desc.add<std::vector<edm::InputTag>>("taggers")->setComment(
        "value maps of the tagger scores, in the order of the members of hlt::ScoutingPFJet");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  static constexpr unsigned int kNTags = 13;
  const edm::EDGetTokenT<edm::View<reco::PFJet>> jets_;
  std::array<edm::EDGetTokenT<edm::ValueMap<float>>, kNTags> tags_;
};

// ---------------------------------------------------------------------------------
// MET / HT: mirrors METTable and HTTable (singletons)
// ---------------------------------------------------------------------------------
class HLTScoutingMETProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingMETProducer(const edm::ParameterSet& ps) : met_(consumes(ps.getParameter<edm::InputTag>("src"))) {
    produces<hlt::ScoutingMET>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<hlt::ScoutingMET>();
    auto met = ev.getHandle(met_);
    if (met.isValid() and not met->empty()) {
      auto const& m = (*met)[0];
      out->pt = m.pt();
      out->phi = m.phi();
      out->px = m.px();
      out->py = m.py();
      out->sumEt = m.sumEt();
      out->mEtSig = m.mEtSig();
    }
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltPFPuppiMETTypeOne"));
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<edm::View<reco::MET>> met_;
};

// ---------------------------------------------------------------------------------
// Vertices: mirrors HLTVertexTableProducer (PV table and, optionally, SV table)
// ---------------------------------------------------------------------------------
class HLTScoutingVertexProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingVertexProducer(const edm::ParameterSet& ps)
      : pvs_(consumes(ps.getParameter<edm::InputTag>("pvSrc"))),
        pfc_(consumes(ps.getParameter<edm::InputTag>("pfSrc"))),
        pvsScore_(consumes(ps.getParameter<edm::InputTag>("pvSrc"))),
        svs_(consumes(ps.getParameter<edm::InputTag>("svSrc"))),
        goodPvCut_(ps.getParameter<std::string>("goodPvCut"), true),
        goodSvCut_(ps.getParameter<std::string>("goodSvCut"), true),
        usePF_(ps.getParameter<bool>("usePF")),
        doSVs_(ps.getParameter<bool>("doSVs")),
        dlenMin_(ps.getParameter<double>("dlenMin")),
        dlenSigMin_(ps.getParameter<double>("dlenSigMin")) {
    produces<std::vector<hlt::ScoutingVertex>>();
    if (doSVs_)
      produces<std::vector<hlt::ScoutingSecondaryVertex>>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto pvsIn = ev.getHandle(pvs_);
    auto pvScoreIn = ev.getHandle(pvsScore_);
    auto svsIn = ev.getHandle(svs_);
    const size_t nPVs = pvsIn.isValid() ? pvsIn->size() : 0;
    const size_t nSVs = svsIn.isValid() ? svsIn->size() : 0;

    // same defaults as the table producer
    hlt::ScoutingVertex pvDefault;
    pvDefault.ndof = pvDefault.chi2 = pvDefault.x = pvDefault.y = pvDefault.z = kNaN;
    pvDefault.xError = pvDefault.yError = pvDefault.zError = kNaN;
    pvDefault.score = pvDefault.sumpt2 = pvDefault.sumpx = pvDefault.sumpy = kNaN;
    hlt::ScoutingSecondaryVertex svDefault;
    svDefault.dlen = svDefault.dlenSig = svDefault.dxy = svDefault.dxySig = svDefault.pAngle = kNaN;
    svDefault.x = svDefault.y = svDefault.z = svDefault.ndof = svDefault.chi2 = kNaN;
    svDefault.pt = svDefault.eta = svDefault.phi = svDefault.mass = kNaN;

    auto pvOut = std::make_unique<std::vector<hlt::ScoutingVertex>>(nPVs, pvDefault);
    auto svOut = std::make_unique<std::vector<hlt::ScoutingSecondaryVertex>>(nSVs, svDefault);

    if (pvsIn.isValid()) {
      const auto& pvs = *pvsIn;
      auto pfcIn = ev.getHandle(pfc_);
      for (size_t i = 0; i < nPVs; ++i) {
        const auto& pv = pvs[i];
        const auto& pos = pv.position();
        auto& o = (*pvOut)[i];
        o.ndof = pv.ndof();
        o.chi2 = pv.normalizedChi2();
        o.x = pv.x();
        o.y = pv.y();
        o.z = pv.z();
        o.xError = pv.xError();
        o.yError = pv.yError();
        o.zError = pv.zError();
        o.nTracks = pv.nTracks();
        o.isGood = goodPvCut_(pv);
        if (pvScoreIn.isValid())
          o.score = pvScoreIn->get(pvsIn.id(), i);

        float sumpt2 = 0.f, sumpx = 0.f, sumpy = 0.f;
        if (usePF_) {
          if (pfcIn.isValid()) {
            for (const auto& obj : *pfcIn) {
              if (obj.charge() == 0 || !obj.trackRef().isNonnull())
                continue;
              const auto dz = std::abs(obj.trackRef()->dz(pos));
              if (dz >= 0.2)
                continue;
              bool isClosest = true;
              for (size_t j = 0; j < nPVs; ++j) {
                if (j == i)
                  continue;
                const auto dz_j = std::abs(obj.trackRef()->dz(pvs[j].position()));
                if (dz_j < dz) {
                  isClosest = false;
                  break;
                }
              }
              if (isClosest) {
                const float pt = obj.pt();
                sumpt2 += pt * pt;
                sumpx += obj.px();
                sumpy += obj.py();
              }
            }
          }
        } else {
          for (auto t = pv.tracks_begin(); t != pv.tracks_end(); ++t) {
            const auto& trk = **t;
            const float pt = trk.pt();
            sumpt2 += pt * pt;
            sumpx += trk.px();
            sumpy += trk.py();
          }
        }
        o.sumpt2 = sumpt2;
        o.sumpx = sumpx;
        o.sumpy = sumpy;
      }

      if (doSVs_ && nPVs > 0 && svsIn.isValid()) {
        const auto& svs = *svsIn;
        VertexDistance3D vdist;
        VertexDistanceXY vdistXY;
        const auto& PV0 = pvsIn->front();
        double pv0_x = PV0.x(), pv0_y = PV0.y(), pv0_z = PV0.z();
        for (size_t i = 0; i < nSVs; ++i) {
          auto const& sv = svs[i];
          auto& o = (*svOut)[i];
          Measurement1D dl = vdist.distance(
              PV0, VertexState(RecoVertex::convertPos(sv.position()), RecoVertex::convertError(sv.error())));
          o.chi2 = sv.vertexNormalizedChi2();
          o.ndof = sv.vertexNdof();
          o.ntracks = sv.numberOfDaughters();
          o.pt = sv.pt();
          o.eta = sv.eta();
          o.phi = sv.phi();
          o.mass = sv.mass();
          o.dlen = dl.value();
          o.dlenSig = dl.significance();
          o.isGood = goodSvCut_(sv) && (dl.value() > dlenMin_) && (dl.significance() > dlenSigMin_);
          double x = sv.vx(), y = sv.vy(), z = sv.vz();
          o.x = x;
          o.y = y;
          o.z = z;
          double dx = (pv0_x - x), dy = (pv0_y - y), dz = (pv0_z - z);
          double pdotv = (dx * sv.px() + dy * sv.py() + dz * sv.pz()) / sv.p() / sqrt(dx * dx + dy * dy + dz * dz);
          o.pAngle = std::acos(pdotv);
          Measurement1D d2d = vdistXY.distance(
              PV0, VertexState(RecoVertex::convertPos(sv.position()), RecoVertex::convertError(sv.error())));
          o.dxy = d2d.value();
          o.dxySig = d2d.significance();
          int sum_charge = 0;
          for (size_t id = 0; id < sv.numberOfDaughters(); ++id)
            sum_charge += sv.daughter(id)->charge();
          o.charge = static_cast<int8_t>(sum_charge);  // the table accumulates in an int8
        }
      }
    }

    // mantissa reduction, same bit counts as the table columns
    for (auto& o : *pvOut) {
      o.ndof = red(o.ndof, 8);
      o.chi2 = red(o.chi2, 8);
      o.x = red(o.x, 10);
      o.y = red(o.y, 10);
      o.z = red(o.z, 16);
      o.xError = red(o.xError, 10);
      o.yError = red(o.yError, 10);
      o.zError = red(o.zError, 16);
      o.score = red(o.score, 8);
      o.sumpt2 = red(o.sumpt2, 10);
      o.sumpx = red(o.sumpx, 10);
      o.sumpy = red(o.sumpy, 10);
    }
    for (auto& o : *svOut) {
      o.dlen = red(o.dlen, 10);
      o.dlenSig = red(o.dlenSig, 10);
      o.dxy = red(o.dxy, 10);
      o.dxySig = red(o.dxySig, 10);
      o.pAngle = red(o.pAngle, 10);
      o.x = red(o.x, 10);
      o.y = red(o.y, 10);
      o.z = red(o.z, 14);
      o.ndof = red(o.ndof, 8);
      o.chi2 = red(o.chi2, 8);
      o.pt = red(o.pt, 10);
      o.eta = red(o.eta, 12);
      o.phi = red(o.phi, 12);
      o.mass = red(o.mass, 10);
    }

    ev.put(std::move(pvOut));
    if (doSVs_)
      ev.put(std::move(svOut));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("pvSrc", edm::InputTag("hltOfflinePrimaryVertices"));
    desc.add<edm::InputTag>("pfSrc", edm::InputTag("hltParticleFlowTmp"));
    desc.add<edm::InputTag>("svSrc", edm::InputTag("hltDeepInclusiveMergedVerticesPF"));
    desc.add<std::string>("goodPvCut", "")->setComment("selection of the isGood flag of the primary vertices");
    desc.add<std::string>("goodSvCut", "")->setComment("selection of the isGood flag of the secondary vertices");
    desc.add<bool>("usePF", true)->setComment("sums over the PF candidates instead of the tracks of the vertex");
    desc.add<bool>("doSVs", false)->setComment("also write the secondary vertices");
    desc.add<double>("dlenMin", 0.);
    desc.add<double>("dlenSigMin", 3.);
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<reco::Vertex>> pvs_;
  const edm::EDGetTokenT<reco::PFCandidateCollection> pfc_;
  const edm::EDGetTokenT<edm::ValueMap<float>> pvsScore_;
  const edm::EDGetTokenT<edm::View<reco::VertexCompositePtrCandidate>> svs_;
  const StringCutObjectSelector<reco::Vertex> goodPvCut_;
  const StringCutObjectSelector<reco::VertexCompositePtrCandidate> goodSvCut_;
  const bool usePF_;
  const bool doSVs_;
  const double dlenMin_, dlenSigMin_;
};

DEFINE_FWK_MODULE(HLTPhase2ScoutingMuonProducer);
DEFINE_FWK_MODULE(HLTScoutingGsfTrackProducer);
DEFINE_FWK_MODULE(HLTPhase2ScoutingEgammaProducer);
DEFINE_FWK_MODULE(HLTScoutingPFJetProducer);
DEFINE_FWK_MODULE(HLTScoutingMETProducer);
DEFINE_FWK_MODULE(HLTScoutingVertexProducer);
