#include "DQMOffline/PFTau/interface/Matchers.h"
#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "DataFormats/Common/interface/View.h"

#include "DataFormats/VertexReco/interface/Vertex.h"
#include "DataFormats/Candidate/interface/Candidate.h"
#include "DataFormats/PatCandidates/interface/PackedCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include <SimDataFormats/PileupSummaryInfo/interface/PileupSummaryInfo.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

class OffsetAnalyzerDQM : public DQMEDAnalyzer {
public:
  OffsetAnalyzerDQM(const edm::ParameterSet&);
  void analyze(const edm::Event&, const edm::EventSetup&) override;

protected:
  //Book histograms
  void bookHistograms(DQMStore::IBooker&, edm::Run const&, edm::EventSetup const&) override;
  int getEtaIndex(float eta);

private:
  struct Plot1D {
    std::string name, title, dir;
    int nxbins;
    double xlow, xhigh;
    MonitorElement* plot;

    Plot1D() : name(""), title(""), dir(""), nxbins(0), xlow(0), xhigh(0), plot(nullptr) {}
    Plot1D(const std::string& n, const std::string& t, const std::string& d, int nx, double x0, double x1)
        : name(n), title(t), dir(d), nxbins(nx), xlow(x0), xhigh(x1), plot(nullptr) {}

    virtual void book(DQMStore::IBooker& booker) {
      booker.setCurrentFolder(dir);
      plot = booker.book1D(name, title, nxbins, xlow, xhigh);
      plot->setStatOverflows(kTRUE);
    }

    virtual void fill(float value) {
      if (plot == nullptr)
        throw cms::Exception("OffsetAnalyzerDQM") << "Histogram " << name << " was not booked";
      plot->Fill(value);
    }

    virtual ~Plot1D() {}
  };

  struct PlotProfile : public Plot1D {
    std::vector<double> xbins;
    int nybins;
    double ylow, yhigh;
    PlotProfile() : Plot1D(), xbins(0), nybins(0), ylow(0), yhigh(0) {}
    PlotProfile(const std::string& n,
                const std::string& t,
                const std::string& d,
                int nx,
                double x0,
                double x1,
                const std::vector<double>& vx,
                int ny,
                double y0,
                double y1)
        : Plot1D(n, t, d, nx, x0, x1), xbins(vx), nybins(ny), ylow(y0), yhigh(y1) {}

    void book(DQMStore::IBooker& booker) override {
      booker.setCurrentFolder(dir);
      plot = booker.bookProfile(name, title, xbins.size() - 1, &xbins[0], nybins, ylow, yhigh, " ");
    }
    //make other booker methods for uniform binning

    void fill2D(double value1, double value2) {
      if (plot == nullptr)
        throw cms::Exception("OffsetAnalyzerDQM") << "Histogram " << name << " was not booked";
      plot->Fill(value1, value2);
    }
  };

  std::map<std::string, Plot1D> th1dPlots;
  std::map<std::string, PlotProfile> offsetPlots;
  std::map<int, std::string> pdgMap;

  std::string offsetPlotBaseName;
  std::vector<std::string> pftypes;
  std::vector<double> etabins;

  int muHigh;
  int npvHigh;

  edm::EDGetTokenT<edm::View<reco::Vertex>> pvToken;
  edm::EDGetTokenT<edm::View<PileupSummaryInfo>> muToken;
  // Read through the base class so that one token serves both inputs:
  // miniAOD pat::PackedCandidate and AOD/HLT reco::PFCandidate both derive
  // from reco::Candidate. Only the PV-attachment test below is type specific.
  edm::EDGetTokenT<edm::View<reco::Candidate>> pfToken;
  std::string dqmDir_;
};

OffsetAnalyzerDQM::OffsetAnalyzerDQM(const edm::ParameterSet& iConfig)
    : dqmDir_(iConfig.getParameter<std::string>("dqmDir")) {
  offsetPlotBaseName = iConfig.getParameter<std::string>("offsetPlotBaseName");

  pvToken = consumes<edm::View<reco::Vertex>>(iConfig.getParameter<edm::InputTag>("pvTag"));
  muToken = consumes<edm::View<PileupSummaryInfo>>(iConfig.getParameter<edm::InputTag>("muTag"));
  pfToken = consumes<edm::View<reco::Candidate>>(iConfig.getParameter<edm::InputTag>("pfTag"));

  etabins = iConfig.getParameter<std::vector<double>>("etabins");
  pftypes = iConfig.getParameter<std::vector<std::string>>("pftypes");

  muHigh = iConfig.getUntrackedParameter<int>("muHigh");
  npvHigh = iConfig.getUntrackedParameter<int>("npvHigh");

  //initialize offset plots
  const auto& offset_psets = iConfig.getParameter<std::vector<edm::ParameterSet>>("offsetPlots");
  for (auto& pset : offset_psets) {
    std::string name = pset.getParameter<std::string>("name");
    std::string title = pset.getParameter<std::string>("title");
    std::string dir = dqmDir_ + pset.getParameter<std::string>("dir");
    std::vector<double> vx = pset.getParameter<std::vector<double>>("vx");
    int ny = pset.getParameter<uint32_t>("ny");
    double y0 = pset.getParameter<double>("y0");
    double y1 = pset.getParameter<double>("y1");

    offsetPlots[name] = PlotProfile(name, title, dir, 0, 0, 0, vx, ny, y0, y1);
  }

  //initialize th1d
  const auto& th1d_psets = iConfig.getParameter<std::vector<edm::ParameterSet>>("th1dPlots");
  for (auto& pset : th1d_psets) {
    std::string name = pset.getParameter<std::string>("name");
    std::string title = pset.getParameter<std::string>("title");
    std::string dir = dqmDir_ + pset.getParameter<std::string>("dir");
    int nx = pset.getParameter<uint32_t>("nx");
    double x0 = pset.getParameter<double>("x0");
    double x1 = pset.getParameter<double>("x1");

    th1dPlots[name] = Plot1D(name, title, dir, nx, x0, x1);
  }

  //create pdg map
  std::vector<uint32_t> pdgKeys = iConfig.getParameter<std::vector<uint32_t>>("pdgKeys");
  std::vector<std::string> pdgStrs = iConfig.getParameter<std::vector<std::string>>("pdgStrs");
  for (int i = 0, n = pdgKeys.size(); i < n; i++)
    pdgMap[pdgKeys[i]] = pdgStrs[i];
}

void OffsetAnalyzerDQM::bookHistograms(DQMStore::IBooker& booker, edm::Run const&, edm::EventSetup const&) {
  for (auto& pair : offsetPlots) {
    pair.second.book(booker);
  }
  for (auto& pair : th1dPlots) {
    pair.second.book(booker);
  }
}

void OffsetAnalyzerDQM::analyze(const edm::Event& iEvent, const edm::EventSetup&) {
  // Number of primary vertices
  edm::Handle<edm::View<reco::Vertex>> vertexHandle;
  iEvent.getByToken(pvToken, vertexHandle);
  // Offline the vertex collection always exists. At HLT it does not: products
  // are made inside filtered paths, so in an event where no relevant path ran
  // the collection is simply absent. Dereferencing then throws ProductNotFound
  // and kills the job, so skip the event instead.
  if (!vertexHandle.isValid()) {
    edm::LogInfo("OffsetAnalyzerDQM") << "no vertex collection in this event; skipping";
    return;
  }

  unsigned int nPVall = vertexHandle->size();
  std::vector<unsigned int> goodPVs;
  goodPVs.reserve(nPVall);
  for (unsigned int i = 0; i < nPVall; i++) {
    const auto& pv = (*vertexHandle)[i];
    th1dPlots["pv_z"].fill(pv.z());
    if (!pv.isFake() && pv.ndof() >= 4 && std::abs(pv.z()) <= 24.0 && std::abs(pv.position().rho()) <= 2.0)
      goodPVs.push_back(i);
  }
  int npv = goodPVs.size();
  th1dPlots["npv"].fill(npv);
  int npv_in_range = npv;
  if (npv_in_range >= npvHigh)
    npv_in_range = npvHigh - 1;  // make sure int_mu won't lead to non-existing ME

  // Pileup
  int int_mu = -1;
  edm::Handle<edm::View<PileupSummaryInfo>> muHandle;
  if (iEvent.getByToken(muToken, muHandle)) {
    const auto& summary = *muHandle;
    auto it = std::find_if(summary.begin(), summary.end(), [](const auto& s) { return s.getBunchCrossing() == 0; });

    if (it == summary.end()) {
      edm::LogError("OffsetAnalyzerDQM") << "Cannot find the in-time pileup info.";
    } else {
      float mu = it->getTrueNumInteractions();
      th1dPlots["mu"].fill(mu);
      int_mu = mu + 0.5;
    }
  }
  if (int_mu >= muHigh)
    int_mu = muHigh - 1;  // make sure int_mu won't lead to non-existing ME

  //create map of pftypes vs total energy / eta
  std::map<std::string, std::vector<double>> m_pftype_pfEt;
  int nEta = etabins.size() - 1;
  for (const auto& pftype : pftypes)
    m_pftype_pfEt[pftype].assign(nEta, 0.0);

  //Fill profile histograms with PF transverse energy versus pseudo-rapidity
  auto fillCandidate = [&](double eta, int pdg, double et, auto isAttachedToPV) {
    int etaIndex = getEtaIndex(eta);
    if (etaIndex == -1)
      return;
    const auto pdgIt = pdgMap.find(std::abs(pdg));
    if (pdgIt == pdgMap.end() || pdgIt->second.empty())
      return;
    std::string pftype = pdgIt->second;
    if (pftype == "chm" && !isAttachedToPV())
      pftype = "chu";  // unmatched charged hadron
    // Look the type up instead of using operator[], which would insert an empty vector
    // (and then be indexed out of bounds) for a type missing from the 'pftypes' parameter.
    const auto typeIt = m_pftype_pfEt.find(pftype);
    if (typeIt == m_pftype_pfEt.end())
      return;
    typeIt->second[etaIndex] += et;
  };

  edm::Handle<edm::View<reco::Candidate>> pfHandle;
  iEvent.getByToken(pfToken, pfHandle);
  if (!pfHandle.isValid()) {
    edm::LogInfo("OffsetAnalyzerDQM") << "no PF candidate collection in this event; skipping";
    return;
  }

  // Collect the tracks fitted to any good PV once per event, so the per-candidate
  // attachment test below is a binary search rather than a scan over every PV track.
  std::vector<reco::TrackRef> goodPVTracks;
  for (unsigned int ipv : goodPVs) {
    const auto& pv = vertexHandle->at(ipv);
    for (auto it = pv.tracks_begin(); it != pv.tracks_end(); ++it)
      goodPVTracks.push_back(it->castTo<reco::TrackRef>());
  }
  std::sort(goodPVTracks.begin(), goodPVTracks.end());  // needed for std::binary_search

  for (unsigned int i = 0, n = pfHandle->size(); i < n; i++) {
    const reco::Candidate& cand = pfHandle->at(i);
    fillCandidate(cand.eta(), cand.pdgId(), cand.et(), [&]() {
      // MiniAOD: PV attachment is precomputed in fromPV(), 3 == used in the fit.
      if (const pat::PackedCandidate* packed = dynamic_cast<const pat::PackedCandidate*>(&cand)) {
        for (unsigned int ipv : goodPVs) {
          if (packed->fromPV(ipv) == 3)
            return true;
        }
        return false;
      }
      // AOD/HLT: reco::PFCandidate has no such flag, so attachment is decided
      // by checking whether the candidate track was fitted to a good PV.
      if (const reco::PFCandidate* pf = dynamic_cast<const reco::PFCandidate*>(&cand)) {
        reco::TrackRef candTrkRef(pf->trackRef());
        if (candTrkRef.isNull())
          return false;
        return std::binary_search(goodPVTracks.begin(), goodPVTracks.end(), candTrkRef);
      }
      return false;
    });
  }

  // Fill the offset profile 'name' (if it was booked) with the per-eta-bin energy; an out-of-range
  // npv or mu simply has no profile, which must not prevent the other profiles from being filled.
  auto fillOffset = [&](const std::string& name, const std::vector<double>& pfEt) {
    const auto plotIt = offsetPlots.find(name);
    if (plotIt == offsetPlots.end())
      return;
    for (int i = 0; i < nEta; i++) {
      double eta = 0.5 * (etabins[i] + etabins[i + 1]);
      plotIt->second.fill2D(eta, pfEt[i]);
    }
  };

  for (const auto& [pftype, pfEt] : m_pftype_pfEt) {
    fillOffset(offsetPlotBaseName + "_npv" + std::to_string(npv_in_range) + "_" + pftype, pfEt);
    if (int_mu != -1)
      fillOffset(offsetPlotBaseName + "_mu" + std::to_string(int_mu) + "_" + pftype, pfEt);
  }
}

int OffsetAnalyzerDQM::getEtaIndex(float eta) {
  int nEta = etabins.size() - 1;

  for (int i = 0; i < nEta; i++) {
    if (etabins[i] <= eta && eta < etabins[i + 1])
      return i;
  }
  if (eta == etabins[nEta])
    return nEta - 1;
  else
    return -1;
}

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(OffsetAnalyzerDQM);
