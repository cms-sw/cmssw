// Converters of the EDM scouting objects back to the flat tables of HLT-NANO
// (NANO:@NGTScouting): same table names, same column names, same column types.
//
//  - HLTScouting*ToNanoProducer, one per lean class: every data member becomes the column
//    of the same name. The values are those stored, so the tables are bit-identical to the
//    ones of HLT-NANO for the classes that mirror it. Members that HLT-NANO does not have
//    (muon charge and hit pattern, GSF tracks of the electrons) are not written.
//  - HLTScoutingPackedToNanoProducer: rebuilds the hltGeneralTrack and hltPFCandidate
//    tables from the packed layout (hlt::ScoutingPackedTrack with the candidate folded in,
//    hlt::ScoutingCandidate, hlt::ScoutingBeamSpot). What the packed layout dropped or
//    rounded cannot come back: see the comments in produce() and the README of the package.
//
// The mantissa reduction of each HLT-NANO column is applied again where the stored value
// already has it, which changes nothing. The columns of the packed tracks are written with
// the precision they are stored with.

#include "DataFormats/Math/interface/libminifloat.h"
#include "DataFormats/NanoAOD/interface/FlatTable.h"
#include "DataFormats/HLTScouting/interface/ScoutingBeamSpot.h"
#include "DataFormats/HLTScouting/interface/ScoutingCandidate.h"
#include "DataFormats/HLTScouting/interface/ScoutingElectron.h"
#include "DataFormats/HLTScouting/interface/ScoutingGsfTrack.h"
#include "DataFormats/HLTScouting/interface/ScoutingMET.h"
#include "DataFormats/HLTScouting/interface/ScoutingMuon.h"
#include "DataFormats/HLTScouting/interface/ScoutingPFJet.h"
#include "DataFormats/HLTScouting/interface/ScoutingPackedTrack.h"
#include "DataFormats/HLTScouting/interface/ScoutingPhoton.h"
#include "DataFormats/HLTScouting/interface/ScoutingSecondaryVertex.h"
#include "DataFormats/HLTScouting/interface/ScoutingV0.h"
#include "DataFormats/HLTScouting/interface/ScoutingVertex.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
  // One column from one data member of the objects of a collection.
  template <typename T, typename M>
  void column(nanoaod::FlatTable& table, const std::vector<T>& objects, const char* name, M T::* member, int bits = -1) {
    std::vector<M> values;
    values.reserve(objects.size());
    for (auto const& o : objects)
      values.push_back(o.*member);
    table.addColumn<M>(name, values, std::string("hlt scouting object member ") + name, bits);
  }

  // The columns of each table: names, types and mantissa bits of HLT-NANO.
  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingVertex>& v) {
    using O = hlt::ScoutingVertex;
    column(t, v, "ndof", &O::ndof, 8);
    column(t, v, "chi2", &O::chi2, 8);
    column(t, v, "x", &O::x, 10);
    column(t, v, "y", &O::y, 10);
    column(t, v, "z", &O::z, 16);
    column(t, v, "xError", &O::xError, 10);
    column(t, v, "yError", &O::yError, 10);
    column(t, v, "zError", &O::zError, 16);
    column(t, v, "isGood", &O::isGood);
    column(t, v, "nTracks", &O::nTracks);
    column(t, v, "score", &O::score, 8);
    column(t, v, "sumpt2", &O::sumpt2, 10);
    column(t, v, "sumpx", &O::sumpx, 10);
    column(t, v, "sumpy", &O::sumpy, 10);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingSecondaryVertex>& v) {
    using O = hlt::ScoutingSecondaryVertex;
    column(t, v, "dlen", &O::dlen, 10);
    column(t, v, "dlenSig", &O::dlenSig, 10);
    column(t, v, "dxy", &O::dxy, 10);
    column(t, v, "dxySig", &O::dxySig, 10);
    column(t, v, "pAngle", &O::pAngle, 10);
    column(t, v, "charge", &O::charge);
    column(t, v, "x", &O::x, 10);
    column(t, v, "y", &O::y, 10);
    column(t, v, "z", &O::z, 14);
    column(t, v, "ndof", &O::ndof, 8);
    column(t, v, "chi2", &O::chi2, 8);
    column(t, v, "ntracks", &O::ntracks);
    column(t, v, "isGood", &O::isGood);
    column(t, v, "pt", &O::pt, 10);
    column(t, v, "eta", &O::eta, 12);
    column(t, v, "phi", &O::phi, 12);
    column(t, v, "mass", &O::mass, 10);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingGsfTrack>& v) {
    using O = hlt::ScoutingGsfTrack;
    column(t, v, "pt", &O::pt);
    column(t, v, "p", &O::p);
    column(t, v, "eta", &O::eta);
    column(t, v, "phi", &O::phi);
    column(t, v, "charge", &O::charge);
    column(t, v, "vx", &O::vx);
    column(t, v, "vy", &O::vy);
    column(t, v, "vz", &O::vz);
    column(t, v, "nhits", &O::nhits);
    column(t, v, "ptMode", &O::ptMode);
    column(t, v, "ptModeError", &O::ptModeError);
    column(t, v, "pxMode", &O::pxMode);
    column(t, v, "pyMode", &O::pyMode);
    column(t, v, "pzMode", &O::pzMode);
    column(t, v, "pMode", &O::pMode);
    column(t, v, "etaMode", &O::etaMode);
    column(t, v, "etaModeError", &O::etaModeError);
    column(t, v, "phiMode", &O::phiMode);
    column(t, v, "phiModeError", &O::phiModeError);
    column(t, v, "chargeMode", &O::chargeMode);
    column(t, v, "lambdaMode", &O::lambdaMode);
    column(t, v, "lambdaModeError", &O::lambdaModeError);
    column(t, v, "thetaMode", &O::thetaMode);
    column(t, v, "thetaModeError", &O::thetaModeError);
    column(t, v, "qoverpMode", &O::qoverpMode);
    column(t, v, "qoverpModeError", &O::qoverpModeError);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingPhoton>& v) {
    using O = hlt::ScoutingPhoton;
    column(t, v, "pt", &O::pt, 10);
    column(t, v, "eta", &O::eta, 10);
    column(t, v, "phi", &O::phi, 10);
    column(t, v, "m", &O::m, 10);
    column(t, v, "sigmaIetaIeta", &O::sigmaIetaIeta, 10);
    column(t, v, "hOverE", &O::hOverE, 10);
    column(t, v, "ecalIso", &O::ecalIso, 10);
    column(t, v, "hcalIso", &O::hcalIso, 10);
    column(t, v, "r9", &O::r9, 10);
    column(t, v, "sMin", &O::sMin, 10);
    column(t, v, "sMaj", &O::sMaj, 10);
    column(t, v, "seedId", &O::seedId);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingElectron>& v) {
    using O = hlt::ScoutingElectron;
    column(t, v, "pt", &O::pt, 10);
    column(t, v, "eta", &O::eta, 10);
    column(t, v, "phi", &O::phi, 10);
    column(t, v, "m", &O::m, 10);
    column(t, v, "dEtaIn", &O::dEtaIn, 10);
    column(t, v, "dPhiIn", &O::dPhiIn, 10);
    column(t, v, "sigmaIetaIeta", &O::sigmaIetaIeta, 10);
    column(t, v, "hOverE", &O::hOverE, 10);
    column(t, v, "ooEMOop", &O::ooEMOop, 10);
    column(t, v, "missingHits", &O::missingHits);
    column(t, v, "ecalIso", &O::ecalIso, 10);
    column(t, v, "hcalIso", &O::hcalIso, 10);
    column(t, v, "trackIso", &O::trackIso, 10);
    column(t, v, "r9", &O::r9, 10);
    column(t, v, "sMin", &O::sMin, 10);
    column(t, v, "sMaj", &O::sMaj, 10);
    column(t, v, "seedId", &O::seedId);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingMuon>& v) {
    using O = hlt::ScoutingMuon;
    column(t, v, "pt", &O::pt);
    column(t, v, "eta", &O::eta);
    column(t, v, "phi", &O::phi);
    column(t, v, "dXY", &O::dXY);
    column(t, v, "dZ", &O::dZ);
    column(t, v, "t0", &O::t0);
    column(t, v, "nPixelHits", &O::nPixelHits);
    column(t, v, "nTrkLays", &O::nTrkLays);
    column(t, v, "nMuHits", &O::nMuHits);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingPFJet>& v) {
    using O = hlt::ScoutingPFJet;
    column(t, v, "pt", &O::pt);
    column(t, v, "phi", &O::phi, 12);
    column(t, v, "eta", &O::eta, 12);
    column(t, v, "mass", &O::mass, 10);
    column(t, v, "area", &O::area, 10);
    column(t, v, "chHEF", &O::chHEF, 6);
    column(t, v, "neHEF", &O::neHEF, 6);
    column(t, v, "chEmEF", &O::chEmEF, 6);
    column(t, v, "neEmEF", &O::neEmEF, 6);
    column(t, v, "muEF", &O::muEF, 6);
    column(t, v, "nCh", &O::nCh);
    column(t, v, "nNh", &O::nNh);
    column(t, v, "nMuons", &O::nMuons);
    column(t, v, "nElectrons", &O::nElectrons);
    column(t, v, "nPhotons", &O::nPhotons);
    column(t, v, "nConstituents", &O::nConstituents);
    column(t, v, "DeepFlavour_prob_b", &O::DeepFlavour_prob_b, 10);
    column(t, v, "DeepFlavour_prob_bb", &O::DeepFlavour_prob_bb, 10);
    column(t, v, "DeepFlavour_prob_c", &O::DeepFlavour_prob_c, 10);
    column(t, v, "DeepFlavour_prob_uds", &O::DeepFlavour_prob_uds, 10);
    column(t, v, "DeepFlavour_prob_g", &O::DeepFlavour_prob_g, 10);
    column(t, v, "DeepFlavour_prob_lepb", &O::DeepFlavour_prob_lepb, 10);
    column(t, v, "ParT_prob_b", &O::ParT_prob_b, 10);
    column(t, v, "ParT_prob_c", &O::ParT_prob_c, 10);
    column(t, v, "ParT_prob_uds", &O::ParT_prob_uds, 10);
    column(t, v, "ParT_prob_g", &O::ParT_prob_g, 10);
    column(t, v, "ParT_prob_taup", &O::ParT_prob_taup, 10);
    column(t, v, "ParT_prob_taum", &O::ParT_prob_taum, 10);
    column(t, v, "ParT_TauvsAll", &O::ParT_TauvsAll, 10);
  }

  void fill(nanoaod::FlatTable& t, const std::vector<hlt::ScoutingV0>& v) {
    using O = hlt::ScoutingV0;
    column(t, v, "pt", &O::pt, 10);
    column(t, v, "eta", &O::eta, 12);
    column(t, v, "phi", &O::phi, 12);
    column(t, v, "mass", &O::mass, 14);
    column(t, v, "pdgId", &O::pdgId);
    column(t, v, "x", &O::x, 10);
    column(t, v, "y", &O::y, 10);
    column(t, v, "z", &O::z, 14);
    column(t, v, "chi2", &O::chi2, 8);
    column(t, v, "ndof", &O::ndof, 8);
    column(t, v, "lxy", &O::lxy, 10);
    column(t, v, "lxySig", &O::lxySig, 10);
    column(t, v, "cosThetaXY", &O::cosThetaXY, 12);
    column(t, v, "l3d", &O::l3d, 10);
    column(t, v, "l3dSig", &O::l3dSig, 10);
    column(t, v, "cosTheta3D", &O::cosTheta3D, 12);
    column(t, v, "posPt", &O::posPt, 10);
    column(t, v, "posEta", &O::posEta, 12);
    column(t, v, "posPhi", &O::posPhi, 12);
    column(t, v, "posTrkIdx", &O::posTrkIdx);
    column(t, v, "posNPixelHits", &O::posNPixelHits);
    column(t, v, "posNStripHits", &O::posNStripHits);
    column(t, v, "posIPSigXY", &O::posIPSigXY, 10);
    column(t, v, "negPt", &O::negPt, 10);
    column(t, v, "negEta", &O::negEta, 12);
    column(t, v, "negPhi", &O::negPhi, 12);
    column(t, v, "negTrkIdx", &O::negTrkIdx);
    column(t, v, "negNPixelHits", &O::negNPixelHits);
    column(t, v, "negNStripHits", &O::negNStripHits);
    column(t, v, "negIPSigXY", &O::negIPSigXY, 10);
  }

  // Nominal mass and charge of the particle type of a PF candidate: the packed layout
  // stores neither.
  float nominalMass(int pdgId) {
    switch (std::abs(pdgId)) {
      case 211:
        return 0.13957039f;
      case 13:
        return 0.1056583755f;
      case 11:
        return 0.00051099895f;
      default:
        return 0.f;
    }
  }
  int chargeOf(int pdgId) {
    switch (std::abs(pdgId)) {
      case 211:
        return pdgId > 0 ? 1 : -1;
      case 11:
      case 13:
        return pdgId > 0 ? -1 : 1;
      default:
        return 0;
    }
  }
}  // namespace

// ---------------------------------------------------------------------------------
// A collection of lean objects -> the table of the same content
// ---------------------------------------------------------------------------------
template <typename T>
class HLTScoutingToNanoProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingToNanoProducer(const edm::ParameterSet& ps)
      : src_(consumes(ps.getParameter<edm::InputTag>("src"))),
        name_(ps.getParameter<std::string>("name")),
        doc_(ps.getParameter<std::string>("doc")) {
    produces<nanoaod::FlatTable>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto const& objects = ev.get(src_);
    auto table = std::make_unique<nanoaod::FlatTable>(objects.size(), name_, false);
    table->setDoc(doc_);
    fill(*table, objects);
    ev.put(std::move(table));
  }
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src");
    desc.add<std::string>("name")->setComment("name of the table, as in HLT-NANO");
    desc.add<std::string>("doc", "");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<T>> src_;
  const std::string name_;
  const std::string doc_;
};

typedef HLTScoutingToNanoProducer<hlt::ScoutingVertex> HLTScoutingVertexToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingSecondaryVertex> HLTScoutingSecondaryVertexToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingGsfTrack> HLTScoutingGsfTrackToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingPhoton> HLTScoutingPhotonToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingElectron> HLTScoutingElectronToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingMuon> HLTScoutingMuonToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingPFJet> HLTScoutingPFJetToNanoProducer;
typedef HLTScoutingToNanoProducer<hlt::ScoutingV0> HLTScoutingV0ToNanoProducer;
DEFINE_FWK_MODULE(HLTScoutingVertexToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingSecondaryVertexToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingGsfTrackToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingPhotonToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingElectronToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingMuonToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingPFJetToNanoProducer);
DEFINE_FWK_MODULE(HLTScoutingV0ToNanoProducer);

// ---------------------------------------------------------------------------------
// MET and HT: one object each -> a singleton table
// ---------------------------------------------------------------------------------
class HLTScoutingMETToNanoProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingMETToNanoProducer(const edm::ParameterSet& ps)
      : src_(consumes(ps.getParameter<edm::InputTag>("src"))),
        name_(ps.getParameter<std::string>("name")),
        doc_(ps.getParameter<std::string>("doc")),
        asHT_(ps.getParameter<bool>("asHT")) {
    produces<nanoaod::FlatTable>();
  }
  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto const& o = ev.get(src_);
    auto table = std::make_unique<nanoaod::FlatTable>(1, name_, true);
    table->setDoc(doc_);
    if (asHT_) {
      // the HT table: sumEt is HT, the other members describe the missing HT
      table->addColumnValue<float>("pt", o.sumEt, "HT");
      table->addColumnValue<float>("mhtPt", o.pt, "missing HT pt");
      table->addColumnValue<float>("mhtPhi", o.phi, "missing HT phi");
      table->addColumnValue<float>("mhtPx", o.px, "missing HT px");
      table->addColumnValue<float>("mhtPy", o.py, "missing HT py");
      table->addColumnValue<float>("mhtSig", o.mEtSig, "missing HT significance");
    } else {
      table->addColumnValue<float>("pt", o.pt, "pt");
      table->addColumnValue<float>("phi", o.phi, "phi");
      table->addColumnValue<float>("px", o.px, "px");
      table->addColumnValue<float>("py", o.py, "py");
      table->addColumnValue<float>("sumEt", o.sumEt, "scalar sum of Et");
      table->addColumnValue<float>("mEtSig", o.mEtSig, "MET significance");
    }
    ev.put(std::move(table));
  }
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src");
    desc.add<std::string>("name");
    desc.add<std::string>("doc", "");
    desc.add<bool>("asHT", false)->setComment("write the column names of the HT table");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<hlt::ScoutingMET> src_;
  const std::string name_;
  const std::string doc_;
  const bool asHT_;
};
DEFINE_FWK_MODULE(HLTScoutingMETToNanoProducer);

// ---------------------------------------------------------------------------------
// Packed tracks and candidates -> the hltGeneralTrack and hltPFCandidate tables
// ---------------------------------------------------------------------------------
class HLTScoutingPackedToNanoProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingPackedToNanoProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("tracks"))),
        others_(consumes(ps.getParameter<edm::InputTag>("candidates"))),
        beamSpot_(consumes(ps.getParameter<edm::InputTag>("beamSpot"))),
        trackName_(ps.getParameter<std::string>("trackName")),
        candidateName_(ps.getParameter<std::string>("candidateName")) {
    produces<nanoaod::FlatTable>("tracks");
    produces<nanoaod::FlatTable>("candidates");
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto const& tracks = ev.get(tracks_);
    auto const& others = ev.get(others_);
    auto const& bs = ev.get(beamSpot_);
    const size_t nt = tracks.size();

    // --- tracks, in the stored order: the indices of the other tables stay valid
    std::vector<float> pt(nt), eta(nt), phi(nt), dXY(nt), dZ(nt), t0(nt, 0.f), vx(nt), vy(nt), vz(nt);
    std::vector<float> charge(nt), chi2(nt), ndof(nt), dzBS(nt), dxyBS(nt);
    std::vector<int16_t> nPixelHits(nt), nTrkLays(nt);
    size_t nOnTrack = 0;
    for (size_t i = 0; i < nt; ++i) {
      auto const& t = tracks[i];
      pt[i] = t.pt;
      eta[i] = t.eta;
      phi[i] = t.phi;
      charge[i] = t.charge;
      chi2[i] = t.chi2();
      ndof[i] = t.ndof;
      nPixelHits[i] = t.nPixelHits;
      nTrkLays[i] = t.nTrkLays;
      dxyBS[i] = t.dxyBS;
      dzBS[i] = t.dzBS;
      // The reference point is taken as the point of closest approach to the beam spot in
      // the transverse plane, which is where the reconstruction puts it; the impact
      // parameters with respect to the origin follow (reco::TrackBase::dxy and dz).
      const double sphi = std::sin(static_cast<double>(phi[i])), cphi = std::cos(static_cast<double>(phi[i]));
      const double x = bs.x0 - t.dxyBS * sphi, y = bs.y0 + t.dxyBS * cphi, z = static_cast<double>(bs.z0) + t.dzBS;
      vx[i] = x;
      vy[i] = y;
      vz[i] = z;
      dXY[i] = -x * sphi + y * cphi;
      dZ[i] = z - (x * cphi + y * sphi) * std::sinh(static_cast<double>(eta[i]));
      if (t.pdgId != 0)
        ++nOnTrack;
    }
    auto trackTable = std::make_unique<nanoaod::FlatTable>(nt, trackName_, false);
    trackTable->setDoc("general tracks rebuilt from the packed scouting layout");
    trackTable->addColumn<float>("pt", pt, "pt (12-bit mantissa in the packed layout)");
    trackTable->addColumn<float>("eta", eta, "eta (16-bit mantissa in the packed layout)");
    trackTable->addColumn<float>("phi", phi, "phi (16-bit mantissa in the packed layout)");
    trackTable->addColumn<float>("dXY", dXY, "dXY with respect to the origin, recomputed");
    trackTable->addColumn<float>("dZ", dZ, "dZ with respect to the origin, recomputed");
    trackTable->addColumn<float>("t0", t0, "not stored in the packed layout: 0");
    trackTable->addColumn<float>("vx", vx, "reference point, recomputed");
    trackTable->addColumn<float>("vy", vy, "reference point, recomputed");
    trackTable->addColumn<float>("vz", vz, "reference point, recomputed");
    trackTable->addColumn<float>("charge", charge, "charge");
    trackTable->addColumn<int16_t>("nPixelHits", nPixelHits, "valid pixel hits");
    trackTable->addColumn<int16_t>("nTrkLays", nTrkLays, "tracker layers with measurement");
    trackTable->addColumn<float>(
        "chi2", chi2, "chi2, from chi2 / ndof stored in steps of 0.05 and saturated at 12.75 in the packed layout");
    trackTable->addColumn<float>("ndof", ndof, "ndof");
    trackTable->addColumn<float>(
        "dzBS", dzBS, "dz with respect to the beam spot (16-bit mantissa in the packed layout)");
    trackTable->addColumn<float>(
        "dxyBS", dxyBS, "dxy with respect to the beam spot (12-bit mantissa in the packed layout)");
    ev.put(std::move(trackTable), "tracks");

    // --- PF candidates: first those stored on a track, in the order of the tracks, then
    // the others in their stored order. The original order is not stored.
    const size_t nc = nOnTrack + others.size();
    std::vector<float> cpt, cphi, ceta, cmass;
    std::vector<int> cpdgId, ccharge, ctrackIndex;
    for (auto* v : {&cpt, &cphi, &ceta, &cmass})
      v->reserve(nc);
    for (auto* v : {&cpdgId, &ccharge, &ctrackIndex})
      v->reserve(nc);
    for (size_t i = 0; i < nt; ++i) {
      auto const& t = tracks[i];
      if (t.pdgId == 0)
        continue;
      cpt.push_back(t.ptRatio * t.pt);
      cphi.push_back(t.phi);
      ceta.push_back(t.eta);
      cmass.push_back(nominalMass(t.pdgId));
      cpdgId.push_back(t.pdgId);
      ccharge.push_back(chargeOf(t.pdgId));
      ctrackIndex.push_back(i);
    }
    for (auto const& c : others) {
      cpt.push_back(c.pt);
      cphi.push_back(c.phi);
      ceta.push_back(c.eta);
      cmass.push_back(nominalMass(c.pdgId));
      cpdgId.push_back(c.pdgId);
      ccharge.push_back(chargeOf(c.pdgId));
      ctrackIndex.push_back(-1);  // the link of a candidate not stored on its track is lost
    }
    auto candTable = std::make_unique<nanoaod::FlatTable>(nc, candidateName_, false);
    candTable->setDoc("PF candidates rebuilt from the packed scouting layout");
    candTable->addColumn<float>("pt", cpt, "pt (12-bit mantissa in the packed layout)");
    candTable->addColumn<float>("phi", cphi, "phi", 12);
    candTable->addColumn<float>("eta", ceta, "eta", 12);
    candTable->addColumn<float>("mass", cmass, "nominal mass of the particle type", 10);
    candTable->addColumn<int>("pdgId", cpdgId, "PDG id");
    candTable->addColumn<int>("charge", ccharge, "charge, from the PDG id");
    candTable->addColumn<int>("trackIndex", ctrackIndex, "index into the track table, -1 if none");
    ev.put(std::move(candTable), "candidates");
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("tracks", edm::InputTag("hltScoutingTracks"));
    desc.add<edm::InputTag>("candidates", edm::InputTag("hltScoutingTracks"));
    desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltScoutingTracks"));
    desc.add<std::string>("trackName", "hltGeneralTrack");
    desc.add<std::string>("candidateName", "hltPFCandidate");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<hlt::ScoutingPackedTrack>> tracks_;
  const edm::EDGetTokenT<std::vector<hlt::ScoutingCandidate>> others_;
  const edm::EDGetTokenT<hlt::ScoutingBeamSpot> beamSpot_;
  const std::string trackName_;
  const std::string candidateName_;
};
DEFINE_FWK_MODULE(HLTScoutingPackedToNanoProducer);
