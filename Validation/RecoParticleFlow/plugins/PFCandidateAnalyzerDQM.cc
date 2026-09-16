// Producer for particle flow candidates. Plots Eta, Phi, Charge, Pt (log freq, bin)
// for different types of particles described in python/defaults_cfi.py
// It actually uses packedCandidates so that we need only MINIAOD contents to run this DQMAnalyzer.
// note: for pt, log freq is done in this producer, but log freq is done by running
// compare.py
// author: Chosila Sutantawibul, April 23, 2020

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/Service.h"

#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/Event.h"

#include "DQMServices/Core/interface/DQMStore.h"
#include "DataFormats/PatCandidates/interface/PackedCandidate.h"
#include "DataFormats/PatCandidates/interface/PackedGenParticle.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "Validation/RecoParticleFlow/interface/ParticleMatcher.h"

#include "TH1F.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <ostream>
#include <map>
#include <sstream>
#include <string>
#include <cstring>

class PFCandidateAnalyzerDQM : public DQMEDAnalyzer {
public:
  explicit PFCandidateAnalyzerDQM(const edm::ParameterSet&);
  void analyze(const edm::Event&, const edm::EventSetup&) override;

protected:
  void bookHistograms(DQMStore::IBooker&, edm::Run const&, edm::EventSetup const&) override;

private:
  struct ParticleCategoryPlots {
    std::string name;
    std::vector<int> pids;
    bool matchAnyPid;
    float etaMin, etaMax;
    bool doEfficiency, doMisID, useLeptonBinning, decomposeForwardMatch;

    bool matchesPid(int pid) const {
      if (matchAnyPid)
        return true;
      return std::find(pids.begin(), pids.end(), pid) != pids.end();
    }
    bool inEtaWindow(float absEta) const { return absEta >= etaMin && absEta < etaMax; }
  };

  // Matching inputs with gen PID mapped to PF classes.
  struct GenParticleInfo {
    float pt_, eta_, phi_;
    int pid;
    float eta() const { return eta_; }
    float phi() const { return phi_; }
  };
  struct RecoCandidateInfo {
    float pt_, eta_, phi_;
    int pid;
    float eta() const { return eta_; }
    float phi() const { return phi_; }
  };

  void bookVariableHist(DQMStore::IBooker& booker,
                        const std::string& meKey,
                        const std::string& histName,
                        const std::string& title,
                        const std::vector<double>& bins);
  void bookParticleCategoryPlots(DQMStore::IBooker& booker);
  void fillParticleLevelPlots(const edm::View<pat::PackedCandidate>& pfCands,
                              const edm::View<pat::PackedGenParticle>& genCands);

  //from config file
  edm::InputTag PFCandTag;
  edm::EDGetTokenT<edm::View<pat::PackedCandidate>> PFCandToken;
  std::vector<double> etabins;
  std::map<std::string, MonitorElement*> me;

  std::map<uint32_t, std::string> pdgMap;

  // particle-level efficiency / misID
  edm::InputTag genCandTag;
  edm::EDGetTokenT<edm::View<pat::PackedGenParticle>> genCandToken;
  float particleDeltaR_ = 0.15;
  float particlePtMin_ = 1.0;
  float particlePtMinEtaPlots_ = 5.0;
  bool enableMisID_ = true;
  std::vector<double> particlePtBins_;
  std::vector<double> particlePtBinsLepton_;
  std::vector<double> particleEtaBins_;
  std::vector<ParticleCategoryPlots> particleCategories_;
};

// constructor
PFCandidateAnalyzerDQM::PFCandidateAnalyzerDQM(const edm::ParameterSet& iConfig) {
  PFCandTag = iConfig.getParameter<edm::InputTag>("PFCandType");
  PFCandToken = consumes<edm::View<pat::PackedCandidate>>(PFCandTag);
  etabins = iConfig.getParameter<std::vector<double>>("etabins");

  //create map of pdgId
  std::vector<uint32_t> pdgKeys = iConfig.getParameter<std::vector<uint32_t>>("pdgKeys");
  std::vector<std::string> pdgStrs = iConfig.getParameter<std::vector<std::string>>("pdgStrs");
  for (int i = 0, n = pdgKeys.size(); i < n; i++)
    pdgMap[pdgKeys[i]] = pdgStrs[i];

  genCandTag = iConfig.getParameter<edm::InputTag>("genCandType");
  genCandToken = consumes<edm::View<pat::PackedGenParticle>>(genCandTag);

  particleDeltaR_ = iConfig.getParameter<double>("particleDeltaR");
  particlePtMin_ = iConfig.getParameter<double>("particlePtMin");
  particlePtMinEtaPlots_ = iConfig.getParameter<double>("particlePtMinEtaPlots");
  enableMisID_ = iConfig.getParameter<bool>("enableMisID");
  particlePtBins_ = iConfig.getParameter<std::vector<double>>("particlePtBins");
  particlePtBinsLepton_ = iConfig.getParameter<std::vector<double>>("particlePtBinsLepton");
  particleEtaBins_ = iConfig.getParameter<std::vector<double>>("particleEtaBins");

  const auto& catPsets = iConfig.getParameter<std::vector<edm::ParameterSet>>("particleCategories");
  for (const auto& pset : catPsets) {
    ParticleCategoryPlots cat;
    cat.name = pset.getParameter<std::string>("name");
    const auto pids32 = pset.getParameter<std::vector<int32_t>>("pids");
    cat.pids.assign(pids32.begin(), pids32.end());
    cat.matchAnyPid = pset.getParameter<bool>("matchAnyPid");
    cat.etaMin = pset.getParameter<double>("etaMin");
    cat.etaMax = pset.getParameter<double>("etaMax");
    cat.doEfficiency = pset.getParameter<bool>("doEfficiency");
    cat.doMisID = pset.getParameter<bool>("doMisID");
    cat.useLeptonBinning = pset.getParameter<bool>("useLeptonBinning");
    cat.decomposeForwardMatch = pset.getParameter<bool>("decomposeForwardMatch");
    particleCategories_.push_back(cat);
  }
}

void PFCandidateAnalyzerDQM::bookHistograms(DQMStore::IBooker& booker, edm::Run const&, edm::EventSetup const&) {
  // all candidate
  booker.setCurrentFolder("ParticleFlow/PackedCandidates/AllCandidate");

  // for eta binning
  int n = etabins.size() - 1;
  float etabinArray[etabins.size()];
  std::copy(etabins.begin(), etabins.end(), etabinArray);

  //eta has variable bin sizes, use 4th def of TH1F constructor
  TH1F* etaHist = new TH1F("AllCandidateEta", "AllCandidateEta", n, etabinArray);
  me["AllCandidateEta"] = booker.book1D("AllCandidateEta", etaHist);

  me["AllCandidateLog10Pt"] = booker.book1D("AllCandidateLog10Pt", "AllCandidateLog10Pt", 120, -2, 4);

  //for phi binnings
  double nPhiBins = 73;
  double phiBinWidth = M_PI / (nPhiBins - 1) * 2.;
  me["AllCandidatePhi"] = booker.book1D(
      "AllCandidatePhi", "AllCandidatePhi", nPhiBins, -M_PI - 0.25 * phiBinWidth, +M_PI + 0.75 * phiBinWidth);

  me["AllCandidateCharge"] = booker.book1D("AllCandidateCharge", "AllCandidateCharge", 3, -1.5, 1.5);
  me["AllCandidatePtLow"] = booker.book1D("AllCandidatePtLow", "AllCandidatePtLow", 100, 0., 5.);
  me["AllCandidatePtMid"] = booker.book1D("AllCandidatePtMid", "AllCandidatePtMid", 100, 0., 200.);
  me["AllCandidatePtHigh"] = booker.book1D("AllCandidatePtHigh", "AllCandidatePtHigh", 100, 0., 1000.);

  std::string etaHistName;
  for (auto& pair : pdgMap) {
    booker.setCurrentFolder("ParticleFlow/PackedCandidates/" + pair.second);

    //TH1F only takes char*, so have to do conversions for histogram name
    etaHistName = pair.second + "Eta";
    TH1F* etaHist = new TH1F(etaHistName.c_str(), etaHistName.c_str(), n, etabinArray);
    me[pair.second + "Eta"] = booker.book1D(pair.second + "Eta", etaHist);

    me[pair.second + "Log10Pt"] = booker.book1D(pair.second + "Log10Pt", pair.second + "Log10Pt", 120, -2, 4);
    me[pair.second + "Phi"] = booker.book1D(
        pair.second + "Phi", pair.second + "Phi", nPhiBins, -M_PI - 0.25 * phiBinWidth, +M_PI + 0.75 * phiBinWidth);
    me[pair.second + "Charge"] = booker.book1D(pair.second + "Charge", pair.second + "Charge", 3, -1.5, 1.5);
    me[pair.second + "PtLow"] = booker.book1D(pair.second + "PtLow", pair.second + "PtLow", 100, 0., 5.);
    me[pair.second + "PtMid"] = booker.book1D(pair.second + "PtMid", pair.second + "PtMid", 100, 0., 200.);
    me[pair.second + "PtHigh"] = booker.book1D(pair.second + "PtHigh", pair.second + "PtHigh", 100, 0., 1000.);
  }

  bookParticleCategoryPlots(booker);
}

void PFCandidateAnalyzerDQM::bookVariableHist(DQMStore::IBooker& booker,
                                              const std::string& meKey,
                                              const std::string& histName,
                                              const std::string& title,
                                              const std::vector<double>& bins) {
  std::vector<float> binsF(bins.begin(), bins.end());
  TH1F* h = new TH1F(histName.c_str(), title.c_str(), static_cast<int>(binsF.size()) - 1, binsF.data());
  me[meKey] = booker.book1D(histName, h);
}

void PFCandidateAnalyzerDQM::bookParticleCategoryPlots(DQMStore::IBooker& booker) {
  for (auto& cat : particleCategories_) {
    booker.setCurrentFolder("ParticleFlow/PackedCandidates/" + cat.name);
    const auto& ptBins = cat.useLeptonBinning ? particlePtBinsLepton_ : particlePtBins_;

    std::ostringstream fidPt, fidEta;
    fidPt << "p_{T} >= " << particlePtMin_ << " GeV, " << cat.etaMin << " <= |eta| < " << cat.etaMax;
    fidEta << "p_{T} >= " << particlePtMinEtaPlots_ << " GeV, " << cat.etaMin << " <= |eta| < " << cat.etaMax;
    const std::string fiducialPt = fidPt.str();
    const std::string fiducialEta = fidEta.str();

    if (cat.doEfficiency) {
      bookVariableHist(booker, cat.name + "_gen_pt", "gen_pt", "Gen p_{T}, " + cat.name + ", " + fiducialPt, ptBins);
      bookVariableHist(booker,
                       cat.name + "_gen_pt_matched",
                       "gen_pt_matched",
                       "Gen p_{T} (matched), " + cat.name + ", " + fiducialPt,
                       ptBins);
      bookVariableHist(
          booker, cat.name + "_gen_eta", "gen_eta", "Gen eta, " + cat.name + ", " + fiducialEta, particleEtaBins_);
      bookVariableHist(booker,
                       cat.name + "_gen_eta_matched",
                       "gen_eta_matched",
                       "Gen eta (matched), " + cat.name + ", " + fiducialEta,
                       particleEtaBins_);
    }

    if (cat.doMisID && enableMisID_) {
      bookVariableHist(booker, cat.name + "_reco_pt", "reco_pt", "Reco p_{T}, " + cat.name + ", " + fiducialPt, ptBins);
      bookVariableHist(
          booker,
          cat.name + "_reco_pt_unmatched",
          "reco_pt_unmatched",
          "Reco p_{T}, unmatched candidate fraction (includes PU in PU samples), " + cat.name + ", " + fiducialPt,
          ptBins);
      bookVariableHist(
          booker, cat.name + "_reco_eta", "reco_eta", "Reco eta, " + cat.name + ", " + fiducialEta, particleEtaBins_);
      bookVariableHist(
          booker,
          cat.name + "_reco_eta_unmatched",
          "reco_eta_unmatched",
          "Reco eta, unmatched candidate fraction (includes PU in PU samples), " + cat.name + ", " + fiducialEta,
          particleEtaBins_);
    }

    if (cat.decomposeForwardMatch) {
      bookVariableHist(booker,
                       cat.name + "_gen_pt_matched_HFEM",
                       "gen_pt_matched_HFEM",
                       "Gen p_{T} matched to HF_EM_particle, " + cat.name + ", " + fiducialPt,
                       ptBins);
      bookVariableHist(booker,
                       cat.name + "_gen_pt_matched_HFhad",
                       "gen_pt_matched_HFhad",
                       "Gen p_{T} matched to HF_hadron, " + cat.name + ", " + fiducialPt,
                       ptBins);
      bookVariableHist(booker,
                       cat.name + "_gen_pt_matched_other",
                       "gen_pt_matched_other",
                       "Gen p_{T} matched to a central-type candidate, " + cat.name + ", " + fiducialPt,
                       ptBins);
      bookVariableHist(booker,
                       cat.name + "_gen_eta_matched_HFEM",
                       "gen_eta_matched_HFEM",
                       "Gen eta matched to HF_EM_particle, " + cat.name + ", " + fiducialEta,
                       particleEtaBins_);
      bookVariableHist(booker,
                       cat.name + "_gen_eta_matched_HFhad",
                       "gen_eta_matched_HFhad",
                       "Gen eta matched to HF_hadron, " + cat.name + ", " + fiducialEta,
                       particleEtaBins_);
      bookVariableHist(booker,
                       cat.name + "_gen_eta_matched_other",
                       "gen_eta_matched_other",
                       "Gen eta matched to a central-type candidate, " + cat.name + ", " + fiducialEta,
                       particleEtaBins_);
    }
  }
}

void PFCandidateAnalyzerDQM::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) {
  //retrieve
  edm::Handle<edm::View<pat::PackedCandidate>> pfHandle;
  iEvent.getByToken(PFCandToken, pfHandle);

  if (!pfHandle.isValid()) {
    edm::LogInfo("OutputInfo") << " failed to retrieve data required by ParticleFlow Task";
    edm::LogInfo("OutputInfo") << " ParticleFlow Task cannot continue...!";
    return;
  } else {
    //Analyze
    // Loop Over Particle Flow Candidates

    for (unsigned int i = 0; i < pfHandle->size(); i++) {
      // Fill Histograms for Candidate Methods
      // all candidates
      me["AllCandidateLog10Pt"]->Fill(log10(pfHandle->at(i).pt()));
      me["AllCandidateEta"]->Fill(pfHandle->at(i).eta());
      me["AllCandidatePhi"]->Fill(pfHandle->at(i).phi());
      me["AllCandidateCharge"]->Fill(pfHandle->at(i).charge());
      me["AllCandidatePtLow"]->Fill(pfHandle->at(i).pt());
      me["AllCandidatePtMid"]->Fill(pfHandle->at(i).pt());
      me["AllCandidatePtHigh"]->Fill(pfHandle->at(i).pt());

      int pdgId = abs(pfHandle->at(i).pdgId());
      if (pdgMap.find(pdgId) != pdgMap.end()) {
        me[pdgMap[pdgId] + "Log10Pt"]->Fill(log10(pfHandle->at(i).pt()));
        me[pdgMap[pdgId] + "Eta"]->Fill(pfHandle->at(i).eta());
        me[pdgMap[pdgId] + "Phi"]->Fill(pfHandle->at(i).phi());
        me[pdgMap[pdgId] + "Charge"]->Fill(pfHandle->at(i).charge());
        me[pdgMap[pdgId] + "PtLow"]->Fill(pfHandle->at(i).pt());
        me[pdgMap[pdgId] + "PtMid"]->Fill(pfHandle->at(i).pt());
        me[pdgMap[pdgId] + "PtHigh"]->Fill(pfHandle->at(i).pt());
      }
    }

    edm::Handle<edm::View<pat::PackedGenParticle>> genHandle;
    iEvent.getByToken(genCandToken, genHandle);
    if (genHandle.isValid()) {
      fillParticleLevelPlots(*pfHandle, *genHandle);
    }
  }
}

void PFCandidateAnalyzerDQM::fillParticleLevelPlots(const edm::View<pat::PackedCandidate>& pfCands,
                                                    const edm::View<pat::PackedGenParticle>& genCands) {
  std::vector<GenParticleInfo> genParticles;
  genParticles.reserve(genCands.size());
  for (const auto& g : genCands) {
    if (g.status() != 1)
      continue;
    if (g.pt() < particlePtMin_)
      continue;
    const int absId = std::abs(g.pdgId());
    if (absId == 12 || absId == 14 || absId == 16)
      continue;

    // Retain generator-stable neutral hadrons, including K0_S and Lambda.
    int remapped;
    if (absId == 11 || absId == 13 || absId == 22)
      remapped = absId;
    else if (std::abs(g.charge()) == 1)
      remapped = 211;
    else
      remapped = 130;

    genParticles.push_back(
        {static_cast<float>(g.pt()), static_cast<float>(g.eta()), static_cast<float>(g.phi()), remapped});
  }

  std::vector<RecoCandidateInfo> recoParticles;
  recoParticles.reserve(pfCands.size());
  for (const auto& c : pfCands) {
    if (c.pt() < particlePtMin_)
      continue;
    recoParticles.push_back(
        {static_cast<float>(c.pt()), static_cast<float>(c.eta()), static_cast<float>(c.phi()), std::abs(c.pdgId())});
  }

  const auto matchResult = pfvalidation::exclusiveMatch(genParticles, recoParticles, particleDeltaR_);

  for (size_t i = 0; i < genParticles.size(); ++i) {
    const auto& g = genParticles[i];
    const float absEta = std::abs(g.eta_);
    const int iMatch = matchResult.refToTarget[i];
    const bool matched = iMatch != -1;
    const int matchedRecoPid = matched ? recoParticles[iMatch].pid : -1;
    const bool inEtaPlots = g.pt_ >= particlePtMinEtaPlots_;

    for (auto& cat : particleCategories_) {
      if (!cat.matchesPid(g.pid) || !cat.inEtaWindow(absEta))
        continue;

      if (cat.doEfficiency) {
        me[cat.name + "_gen_pt"]->Fill(g.pt_);
        if (inEtaPlots)
          me[cat.name + "_gen_eta"]->Fill(g.eta_);
        if (matched) {
          me[cat.name + "_gen_pt_matched"]->Fill(g.pt_);
          if (inEtaPlots)
            me[cat.name + "_gen_eta_matched"]->Fill(g.eta_);
        }
      }

      if (cat.decomposeForwardMatch && matched) {
        if (matchedRecoPid == 2) {
          me[cat.name + "_gen_pt_matched_HFEM"]->Fill(g.pt_);
          if (inEtaPlots)
            me[cat.name + "_gen_eta_matched_HFEM"]->Fill(g.eta_);
        } else if (matchedRecoPid == 1) {
          me[cat.name + "_gen_pt_matched_HFhad"]->Fill(g.pt_);
          if (inEtaPlots)
            me[cat.name + "_gen_eta_matched_HFhad"]->Fill(g.eta_);
        } else {
          me[cat.name + "_gen_pt_matched_other"]->Fill(g.pt_);
          if (inEtaPlots)
            me[cat.name + "_gen_eta_matched_other"]->Fill(g.eta_);
        }
      }
    }
  }

  if (!enableMisID_)
    return;

  for (size_t j = 0; j < recoParticles.size(); ++j) {
    const auto& r = recoParticles[j];
    const float absEta = std::abs(r.eta_);
    const bool matched = matchResult.targetToRef[j] != -1;
    const bool inEtaPlots = r.pt_ >= particlePtMinEtaPlots_;

    for (auto& cat : particleCategories_) {
      if (!cat.doMisID || !cat.matchesPid(r.pid) || !cat.inEtaWindow(absEta))
        continue;

      me[cat.name + "_reco_pt"]->Fill(r.pt_);
      if (inEtaPlots)
        me[cat.name + "_reco_eta"]->Fill(r.eta_);
      if (!matched) {
        me[cat.name + "_reco_pt_unmatched"]->Fill(r.pt_);
        if (inEtaPlots)
          me[cat.name + "_reco_eta_unmatched"]->Fill(r.eta_);
      }
    }
  }
}

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(PFCandidateAnalyzerDQM);
