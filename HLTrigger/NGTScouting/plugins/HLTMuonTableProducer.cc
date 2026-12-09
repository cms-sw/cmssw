// Phase-2 HLT muon table (NGT scouting): one row per L3 muon candidate (hltPhase2L3MuonCandidates), i.e. the objects the
// HLT muon filters cut on. Kinematics are those of the candidate (the inner-track momentum, as in the L3 muon filters and
// as in the Run-3 scouting muons); the muon-system information comes from the reco::Muon of the candidate (matched via
// the shared inner track) and the isolations from the value maps of the HLT isolation producers. The variable names follow
// the Run-3 scouting muon table (PhysicsTools/NanoAOD/python/run3scouting_cff.py).
//
//   isoMaps      RecoChargedCandidateIsolationMap (AssociationMap<OneToValue<RecoChargedCandidateCollection, float>>):
//                ECAL / HCAL PF-cluster and HGCAL layer-cluster isolations
//   valueMaps    edm::ValueMap<double> keyed on the candidates (e.g. the combined relative track isolation)
// An isolation that was not computed for a candidate (map absent in the event, or candidate not in the map) is -1.
// Columns that need the reco::Muon are -1 (counts) / 0 (masks) when no muon is found for the candidate.
#include "DataFormats/Common/interface/AssociationMap.h"
#include "DataFormats/Common/interface/OneToValue.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/MuonReco/interface/Muon.h"
#include "DataFormats/MuonReco/interface/MuonFwd.h"
#include "DataFormats/NanoAOD/interface/FlatTable.h"
#include "DataFormats/RecoCandidate/interface/RecoChargedCandidate.h"
#include "DataFormats/RecoCandidate/interface/RecoChargedCandidateFwd.h"
#include "DataFormats/RecoCandidate/interface/RecoChargedCandidateIsolation.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

#include <unordered_map>

class HLTMuonTableProducer : public edm::global::EDProducer<> {
public:
  explicit HLTMuonTableProducer(const edm::ParameterSet&);
  static void fillDescriptions(edm::ConfigurationDescriptions&);
  void produce(edm::StreamID, edm::Event&, const edm::EventSetup&) const override;

private:
  using IsoMap = reco::RecoChargedCandidateIsolationMap;
  struct MapVar {
    std::string name, doc;
  };

  const edm::EDGetTokenT<reco::RecoChargedCandidateCollection> candToken_;
  const edm::EDGetTokenT<reco::MuonCollection> muonToken_;
  const std::string name_, doc_;
  const int precision_;
  const bool storeTrackParameters_;
  std::vector<edm::EDGetTokenT<IsoMap>> isoTokens_;
  std::vector<MapVar> isoVars_;
  std::vector<edm::EDGetTokenT<edm::ValueMap<double>>> valueTokens_;
  std::vector<MapVar> valueVars_;
};

HLTMuonTableProducer::HLTMuonTableProducer(const edm::ParameterSet& ps)
    : candToken_(consumes(ps.getParameter<edm::InputTag>("src"))),
      muonToken_(consumes(ps.getParameter<edm::InputTag>("muons"))),
      name_(ps.getParameter<std::string>("name")),
      doc_(ps.getParameter<std::string>("doc")),
      precision_(ps.getParameter<int>("precision")),
      storeTrackParameters_(ps.getParameter<bool>("storeTrackParameters")) {
  for (const auto& p : ps.getParameter<std::vector<edm::ParameterSet>>("isoMaps")) {
    isoTokens_.push_back(consumes<IsoMap>(p.getParameter<edm::InputTag>("src")));
    isoVars_.push_back({p.getParameter<std::string>("name"), p.getParameter<std::string>("doc")});
  }
  for (const auto& p : ps.getParameter<std::vector<edm::ParameterSet>>("valueMaps")) {
    valueTokens_.push_back(consumes<edm::ValueMap<double>>(p.getParameter<edm::InputTag>("src")));
    valueVars_.push_back({p.getParameter<std::string>("name"), p.getParameter<std::string>("doc")});
  }
  produces<nanoaod::FlatTable>();
}

void HLTMuonTableProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription mapVar;
  mapVar.add<std::string>("name");
  mapVar.add<edm::InputTag>("src");
  mapVar.add<std::string>("doc", "");
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("hltPhase2L3MuonCandidates"))
      ->setComment("L3 muon candidates (reco::RecoChargedCandidate): one row each");
  desc.add<edm::InputTag>("muons", edm::InputTag("hltPhase2L3Muons"))
      ->setComment("reco::Muon collection the candidates were made from (muon-system information)");
  desc.add<std::string>("name", "hltMuon");
  desc.add<std::string>("doc", "HLT L3 muons");
  desc.add<int>("precision", 10)->setComment("mantissa bits of the float columns");
  desc.add<bool>("storeTrackParameters", false)
      ->setComment("also store the inner-track helix parameters, their errors, covariances and reference point");
  desc.addVPSet("isoMaps", mapVar, {})->setComment("RecoChargedCandidateIsolationMap inputs, one float column each");
  desc.addVPSet("valueMaps", mapVar, {})->setComment("edm::ValueMap<double> inputs, one float column each");
  descriptions.addWithDefaultLabel(desc);
}

void HLTMuonTableProducer::produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup&) const {
  auto candHandle = iEvent.getHandle(candToken_);
  const size_t n = candHandle.isValid() ? candHandle->size() : 0;

  // reco::Muon of each candidate: the L3 candidate producer takes the muon's inner track (or its best track)
  std::unordered_map<const reco::Track*, const reco::Muon*> muonOfTrack;
  if (auto muonHandle = iEvent.getHandle(muonToken_); muonHandle.isValid()) {
    for (const auto& mu : *muonHandle) {
      if (mu.innerTrack().isNonnull())
        muonOfTrack.emplace(mu.innerTrack().get(), &mu);
      if (mu.muonBestTrack().isNonnull())
        muonOfTrack.emplace(mu.muonBestTrack().get(), &mu);
    }
  }

  std::vector<float> pt(n), eta(n), phi(n), ptGlobal(n, -1.f), normChi2(n, -1.f);
  std::vector<int16_t> charge(n);
  std::vector<int> type(n, 0);
  std::vector<int16_t> nSaHits(n, -1), nSaStations(n, -1), nGlbMuonHits(n, -1), nChambers(n, -1),
      nChambersCSCorDT(n, -1), nMatches(n, -1), nMatchedStations(n, -1), nExpectedMatchedStations(n, -1),
      nMatchedRPCLayers(n, -1);
  std::vector<uint16_t> stationMask(n, 0), rpcLayerMask(n, 0);
  std::vector<int16_t> nPixelHits(n, -1), nStripHits(n, -1), nPixelLayers(n, -1), nTrackerLayers(n, -1);
  std::vector<float> trkChi2(n, -1.f), trkNdof(n, -1.f), dxy(n, 0.f), dz(n, 0.f), dxyErr(n, -1.f), dzErr(n, -1.f),
      t0(n, 0.f);
  constexpr int kNPar = 13;  // optional track parameters
  std::vector<std::vector<float>> par(storeTrackParameters_ ? kNPar : 0, std::vector<float>(n, 0.f));

  for (size_t i = 0; i < n; ++i) {
    const auto& cand = (*candHandle)[i];
    pt[i] = cand.pt();
    eta[i] = cand.eta();
    phi[i] = cand.phi();
    charge[i] = cand.charge();
    const reco::TrackRef trk = cand.track();
    if (trk.isNonnull() && trk.isAvailable()) {
      const auto& hp = trk->hitPattern();
      nPixelHits[i] = hp.numberOfValidPixelHits();
      nStripHits[i] = hp.numberOfValidStripHits();
      nPixelLayers[i] = hp.pixelLayersWithMeasurement();
      nTrackerLayers[i] = hp.trackerLayersWithMeasurement();
      trkChi2[i] = trk->chi2();
      trkNdof[i] = trk->ndof();
      dxy[i] = trk->dxy();
      dz[i] = trk->dz();
      dxyErr[i] = trk->dxyError();
      dzErr[i] = trk->dzError();
      t0[i] = trk->t0();
      if (storeTrackParameters_) {
        const float v[kNPar] = {float(trk->qoverp()),
                                float(trk->lambda()),
                                float(trk->dsz()),
                                float(trk->qoverpError()),
                                float(trk->lambdaError()),
                                float(trk->phiError()),
                                float(trk->dszError()),
                                float(trk->covariance(0, 1)),
                                float(trk->covariance(0, 2)),
                                float(trk->covariance(0, 3)),
                                float(trk->vx()),
                                float(trk->vy()),
                                float(trk->vz())};
        for (int k = 0; k < kNPar; ++k)
          par[k][i] = v[k];
      }
      auto it = muonOfTrack.find(trk.get());
      if (it != muonOfTrack.end()) {
        const reco::Muon& mu = *it->second;
        type[i] = mu.type();
        if (mu.globalTrack().isNonnull()) {
          ptGlobal[i] = mu.globalTrack()->pt();
          normChi2[i] = mu.globalTrack()->normalizedChi2();
          nGlbMuonHits[i] = mu.globalTrack()->hitPattern().numberOfValidMuonHits();
        }
        if (mu.outerTrack().isNonnull()) {
          nSaHits[i] = mu.outerTrack()->hitPattern().numberOfValidMuonHits();
          nSaStations[i] = mu.outerTrack()->hitPattern().muonStationsWithValidHits();
        }
        nChambers[i] = mu.numberOfChambers();
        nChambersCSCorDT[i] = mu.numberOfChambersCSCorDT();
        nMatches[i] = mu.numberOfMatches();
        nMatchedStations[i] = mu.numberOfMatchedStations();
        nExpectedMatchedStations[i] = mu.expectedNnumberOfMatchedStations();
        stationMask[i] = mu.stationMask();
        nMatchedRPCLayers[i] = mu.numberOfMatchedRPCLayers();
        rpcLayerMask[i] = mu.RPClayerMask();
      }
    }
  }

  auto table = std::make_unique<nanoaod::FlatTable>(n, name_, false, false);
  table->setDoc(doc_);
  const int p = precision_;
  table->addColumn<float>("pt", pt, "pT of the L3 candidate (inner track) (GeV)", p);
  table->addColumn<float>("eta", eta, "eta", p);
  table->addColumn<float>("phi", phi, "phi (rad)", p);
  table->addColumn<int16_t>("charge", charge, "charge");
  table->addColumn<int>("type", type, "reco::Muon type bit mask (global 2, tracker 4, standalone 8; 0: no muon found)");
  table->addColumn<float>("ptGlobal", ptGlobal, "pT of the global track (-1: not a global muon) (GeV)", p);
  table->addColumn<float>("normchi2", normChi2, "normalized chi2 of the global track (-1: not a global muon)", p);
  table->addColumn<int16_t>("nValidStandAloneMuonHits", nSaHits, "valid muon hits of the standalone track");
  table->addColumn<int16_t>(
      "nStandAloneMuonMatchedStations", nSaStations, "muon stations with valid hits of the standalone track");
  table->addColumn<int16_t>("nValidRecoMuonHits", nGlbMuonHits, "valid muon hits of the global track");
  table->addColumn<int16_t>("nRecoMuonChambers", nChambers, "muon chambers");
  table->addColumn<int16_t>("nRecoMuonChambersCSCorDT", nChambersCSCorDT, "CSC or DT muon chambers");
  table->addColumn<int16_t>("nRecoMuonMatches", nMatches, "matched muon segments");
  table->addColumn<int16_t>("nRecoMuonMatchedStations", nMatchedStations, "matched muon stations");
  table->addColumn<int16_t>(
      "nRecoMuonExpectedMatchedStations", nExpectedMatchedStations, "expected number of matched muon stations");
  table->addColumn<uint16_t>("recoMuonStationMask", stationMask, "bit mask of the matched muon stations");
  table->addColumn<int16_t>("nRecoMuonMatchedRPCLayers", nMatchedRPCLayers, "matched RPC layers");
  table->addColumn<uint16_t>("recoMuonRPClayerMask", rpcLayerMask, "bit mask of the matched RPC layers");
  table->addColumn<int16_t>("nValidPixelHits", nPixelHits, "valid pixel hits of the inner track");
  table->addColumn<int16_t>("nValidStripHits", nStripHits, "valid strip hits of the inner track");
  table->addColumn<int16_t>(
      "nPixelLayersWithMeasurement", nPixelLayers, "pixel layers with a measurement (inner track)");
  table->addColumn<int16_t>(
      "nTrackerLayersWithMeasurement", nTrackerLayers, "tracker layers with a measurement (inner track)");
  table->addColumn<float>("trk_chi2", trkChi2, "chi2 of the inner track", p);
  table->addColumn<float>("trk_ndof", trkNdof, "degrees of freedom of the inner track", p);
  table->addColumn<float>("trk_dxy", dxy, "dxy of the inner track w.r.t. (0, 0, 0) (cm)", p);
  table->addColumn<float>("trk_dz", dz, "dz of the inner track w.r.t. (0, 0, 0) (cm)", p);
  table->addColumn<float>("trk_dxyError", dxyErr, "dxy error of the inner track (cm)", p);
  table->addColumn<float>("trk_dzError", dzErr, "dz error of the inner track (cm)", p);
  table->addColumn<float>("t0", t0, "time of the inner track (ns)", p);
  if (storeTrackParameters_) {
    const char* names[kNPar] = {"trk_qoverp",
                                "trk_lambda",
                                "trk_dsz",
                                "trk_qoverpError",
                                "trk_lambdaError",
                                "trk_phiError",
                                "trk_dszError",
                                "trk_qoverp_lambda_cov",
                                "trk_qoverp_phi_cov",
                                "trk_qoverp_dxy_cov",
                                "trk_vx",
                                "trk_vy",
                                "trk_vz"};
    for (int k = 0; k < kNPar; ++k)
      table->addColumn<float>(
          names[k], par[k], std::string("inner track ") + names[k] + " (as in the Run-3 scouting muons)", p);
  }

  for (size_t k = 0; k < isoTokens_.size(); ++k) {
    std::vector<float> v(n, -1.f);
    if (auto h = iEvent.getHandle(isoTokens_[k]); h.isValid()) {
      for (size_t i = 0; i < n; ++i) {
        auto it = h->find(reco::RecoChargedCandidateRef(candHandle, i));
        if (it != h->end())
          v[i] = it->val;
      }
    }
    table->addColumn<float>(isoVars_[k].name, v, isoVars_[k].doc + " (-1: not computed)", p);
  }
  for (size_t k = 0; k < valueTokens_.size(); ++k) {
    std::vector<float> v(n, -1.f);
    if (auto h = iEvent.getHandle(valueTokens_[k]); h.isValid() && n > 0 && h->contains(candHandle.id())) {
      for (size_t i = 0; i < n; ++i)
        v[i] = (*h)[reco::RecoChargedCandidateRef(candHandle, i)];
    }
    table->addColumn<float>(valueVars_[k].name, v, valueVars_[k].doc + " (-1: not computed)", p);
  }
  iEvent.put(std::move(table));
}

DEFINE_FWK_MODULE(HLTMuonTableProducer);
