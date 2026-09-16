// Harvest matched-gen and unmatched-reco fractions with binomial errors.
// Forward matches are also split into HF electromagnetic, HF hadronic, and other.

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "DQMServices/Core/interface/DQMEDHarvester.h"
#include "DQMServices/Core/interface/DQMStore.h"

#include "TH1F.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

class PFCandidateDQMPostProcessor : public DQMEDHarvester {
public:
  explicit PFCandidateDQMPostProcessor(const edm::ParameterSet&);

private:
  void dqmEndJob(DQMStore::IBooker&, DQMStore::IGetter&) override;

  // Skip missing inputs and empty denominators.
  void divideAndBook(DQMStore::IBooker& ibook,
                     DQMStore::IGetter& iget,
                     const std::vector<std::string>& booked,
                     const std::string& dir,
                     const std::string& numName,
                     const std::string& denName,
                     const std::string& outName,
                     const std::string& title);

  struct CategoryHarvestInfo {
    std::string name;
    double etaMin, etaMax;
    bool doEfficiency, doMisID, decomposeForwardMatch;
  };

  std::string baseDir_;
  double particlePtMin_ = 1.0;
  double particlePtMinEtaPlots_ = 5.0;
  std::vector<CategoryHarvestInfo> particleCategories_;
};

PFCandidateDQMPostProcessor::PFCandidateDQMPostProcessor(const edm::ParameterSet& iConfig) {
  baseDir_ = iConfig.getParameter<std::string>("baseDir");
  particlePtMin_ = iConfig.getParameter<double>("particlePtMin");
  particlePtMinEtaPlots_ = iConfig.getParameter<double>("particlePtMinEtaPlots");

  const auto& catPsets = iConfig.getParameter<std::vector<edm::ParameterSet>>("particleCategories");
  for (const auto& pset : catPsets) {
    CategoryHarvestInfo cat;
    cat.name = pset.getParameter<std::string>("name");
    cat.etaMin = pset.getParameter<double>("etaMin");
    cat.etaMax = pset.getParameter<double>("etaMax");
    cat.doEfficiency = pset.getParameter<bool>("doEfficiency");
    cat.doMisID = pset.getParameter<bool>("doMisID");
    cat.decomposeForwardMatch = pset.getParameter<bool>("decomposeForwardMatch");
    particleCategories_.push_back(cat);
  }
}

void PFCandidateDQMPostProcessor::divideAndBook(DQMStore::IBooker& ibook,
                                                DQMStore::IGetter& iget,
                                                const std::vector<std::string>& booked,
                                                const std::string& dir,
                                                const std::string& numName,
                                                const std::string& denName,
                                                const std::string& outName,
                                                const std::string& title) {
  const std::string numFull = dir + numName;
  const std::string denFull = dir + denName;
  if (std::find(booked.begin(), booked.end(), numFull) == booked.end() ||
      std::find(booked.begin(), booked.end(), denFull) == booked.end())
    return;

  MonitorElement* meNum = iget.get(numFull);
  MonitorElement* meDen = iget.get(denFull);
  TH1F* hNum = meNum->getTH1F();
  TH1F* hDen = meDen->getTH1F();
  if (hDen->GetEntries() == 0)
    return;

  TH1F* hOut = (TH1F*)hDen->Clone(outName.c_str());
  hOut->SetTitle(title.c_str());
  hOut->Reset();
  hOut->Divide(hNum, hDen, 1, 1, "B");

  ibook.setCurrentFolder(dir.substr(0, dir.size() - 1));  // drop trailing '/'
  ibook.book1D(outName, hOut);
}

void PFCandidateDQMPostProcessor::dqmEndJob(DQMStore::IBooker& ibook_, DQMStore::IGetter& iget_) {
  for (const auto& cat : particleCategories_) {
    const std::string dir = baseDir_ + cat.name + "/";

    iget_.setCurrentFolder(dir);
    std::vector<std::string> booked = iget_.getMEs();
    std::for_each(booked.begin(), booked.end(), [&](auto& s) { s.insert(0, dir); });

    std::ostringstream fidPt, fidEta;
    fidPt << "p_{T} >= " << particlePtMin_ << " GeV, " << cat.etaMin << " <= |eta| < " << cat.etaMax;
    fidEta << "p_{T} >= " << particlePtMinEtaPlots_ << " GeV, " << cat.etaMin << " <= |eta| < " << cat.etaMax;
    const std::string fiducialPt = fidPt.str();
    const std::string fiducialEta = fidEta.str();

    if (cat.doEfficiency) {
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_pt_matched",
                    "gen_pt",
                    "efficiency_pt",
                    "Efficiency, " + cat.name + ", " + fiducialPt);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_eta_matched",
                    "gen_eta",
                    "efficiency_eta",
                    "Efficiency, " + cat.name + ", " + fiducialEta);
    }

    if (cat.doMisID) {
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "reco_pt_unmatched",
                    "reco_pt",
                    "misid_pt",
                    "Unmatched candidate fraction (includes PU in PU samples), " + cat.name + ", " + fiducialPt);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "reco_eta_unmatched",
                    "reco_eta",
                    "misid_eta",
                    "Unmatched candidate fraction (includes PU in PU samples), " + cat.name + ", " + fiducialEta);
    }

    if (cat.decomposeForwardMatch) {
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_pt_matched_HFEM",
                    "gen_pt",
                    "matched_fraction_HFEM_pt",
                    "Fraction matched to HF_EM_particle, " + cat.name + ", " + fiducialPt);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_pt_matched_HFhad",
                    "gen_pt",
                    "matched_fraction_HFhad_pt",
                    "Fraction matched to HF_hadron, " + cat.name + ", " + fiducialPt);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_pt_matched_other",
                    "gen_pt",
                    "matched_fraction_other_pt",
                    "Fraction matched to a central-type candidate, " + cat.name + ", " + fiducialPt);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_eta_matched_HFEM",
                    "gen_eta",
                    "matched_fraction_HFEM_eta",
                    "Fraction matched to HF_EM_particle, " + cat.name + ", " + fiducialEta);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_eta_matched_HFhad",
                    "gen_eta",
                    "matched_fraction_HFhad_eta",
                    "Fraction matched to HF_hadron, " + cat.name + ", " + fiducialEta);
      divideAndBook(ibook_,
                    iget_,
                    booked,
                    dir,
                    "gen_eta_matched_other",
                    "gen_eta",
                    "matched_fraction_other_eta",
                    "Fraction matched to a central-type candidate, " + cat.name + ", " + fiducialEta);
    }
  }
}

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(PFCandidateDQMPostProcessor);
