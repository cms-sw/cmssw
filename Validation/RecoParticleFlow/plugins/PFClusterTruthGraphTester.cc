// ECAL PF-cluster validation against the MC truth graph (caloBoundary level).
// Mirrors PFClusterTester: same thresholds, matching modes and histogram variables.

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/ParticleFlowReco/interface/PFCluster.h"
#include "DataFormats/ParticleFlowReco/interface/PFClusterFwd.h"
#include "DataFormats/ParticleFlowReco/interface/PFRecHit.h"
#include "DataFormats/ParticleFlowReco/interface/PFRecHitFwd.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"
#include "PhysicsTools/TruthInfo/interface/SubgraphHitView.h"
#include "SimDataFormats/Associations/interface/TICLAssociationMap.h"
#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"
#include "Validation/RecoParticleFlow/interface/PFClusterTruthGraphUtils.h"

class PFClusterTruthGraphTester : public DQMEDAnalyzer {
public:
  explicit PFClusterTruthGraphTester(const edm::ParameterSet&);
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  using MapType = ticl::TICLAssociationMap<ticl::mapWithSharedEnergyAndScore>;
  using Vals = std::unordered_map<std::string, double>;
  using UMap = std::unordered_map<std::string, MonitorElement*>;
  using Range2D = std::tuple<unsigned, float, float, unsigned, float, float>;
  using Range1D = std::tuple<unsigned, float, float>;

  void bookHistograms(DQMStore::IBooker&, edm::Run const&, edm::EventSetup const&) override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;

  static std::string doubleToString(double x);
  static void fill1D(UMap const& hists, Vals const& vals);
  static void fill2D(UMap const& hists, Vals const& vals);
  UMap book1DSet(DQMStore::IBooker&, std::string const& name, std::string const& title, auto const& ranges) const;
  UMap book2DSet(DQMStore::IBooker&, std::string const& name, std::string const& title, auto const& ranges) const;
  static Vals recoVals(reco::PFCluster const& cluster);

  // Matching of one truth-to-reco row element at one threshold, as in PFClusterTester.
  bool passMatch(MapType::AssociationElementType const& el, double thresh) const {
    return doMatchByScore_ ? el.score() < thresh : el.sharedEnergy() > thresh;
  }

  const edm::ESGetToken<CaloGeometry, CaloGeometryRecord> geometryToken_;
  const edm::EDGetTokenT<reco::PFRecHitCollection> rechitToken_;
  const edm::EDGetTokenT<reco::PFClusterCollection> clusterToken_;
  const edm::EDGetTokenT<truth::Graph> graphToken_;
  const edm::EDGetTokenT<truth::LogicalGraphHitIndex> hitIndexToken_;
  const edm::EDGetTokenT<std::vector<unsigned int>> targetsToken_;
  const edm::EDGetTokenT<std::vector<unsigned int>> eligibilityToken_;
  const edm::EDGetTokenT<MapType> truthToRecoToken_;
  const edm::EDGetTokenT<MapType> recoToTruthToken_;
  const edm::EDGetTokenT<MapType> recoToTruthAllToken_;

  const std::vector<double> thresholds_;
  const unsigned nThr_;
  const double ptCut_;
  const double etaCut_;
  const double recoEnergyCut_;
  const bool doMatchByScore_;
  const bool requireZeroEligibility_;
  const double responseMax_;
  const unsigned responseBins_;
  const std::string outFolder_;

  const std::unordered_map<std::string, Range1D> varsTruth_ = {
      {"En", {250, 0., 250.}},
      {"Pt", {200, 0., 200.}},
      {"PtLow", {100, 0., 10.}},
      {"Eta", {50, -6.5, 6.5}},
      {"Phi", {50, -3.5, 3.5}},
      {"Mult", {160, 0., 800.}},
  };
  const std::unordered_map<std::string, Range1D> varsReco_ = {
      {"En", {250, 0., 250.}},
      {"Pt", {200, 0., 200.}},
      {"PtLow", {100, 0., 10.}},
      {"Eta", {50, -6.5, 6.5}},
      {"Phi", {50, -3.5, 3.5}},
      {"Mult", {200, 0., 200.}},
      {"Time", {60, -60., 60.}},
  };
  const std::unordered_map<std::string, Range2D> vars2dRecoHits_ = {
      {"En_Eta", {125, 0., 250., 50, -6.5, 6.5}},
      {"En_Phi", {125, 0., 250., 50, -3.5, 3.5}},
      {"Eta_Phi", {50, -6.5, 6.5, 50, -3.5, 3.5}},
      {"En_Time", {125, 0., 250., 200, -100., 100.}},
      {"Eta_Time", {50, -6.5, 6.5, 200, -100., 100.}},
      {"Phi_Time", {50, -3.5, 3.5, 200, -100., 100.}},
  };
  const std::unordered_map<std::string, Range2D> vars2dReco_ = {
      {"En_Eta", {125, 0., 250., 50, -6.5, 6.5}},
      {"En_Phi", {125, 0., 250., 50, -3.5, 3.5}},
      {"En_Mult", {125, 0., 250., 200, 0., 200.}},
      {"Eta_Phi", {50, -6.5, 6.5, 50, -3.5, 3.5}},
      {"Pt_Eta", {100, 0., 200., 50, -6.5, 6.5}},
      {"Pt_Phi", {100, 0., 200., 50, -3.5, 3.5}},
      {"Pt_Mult", {100, 0., 200., 200, 0., 200.}},
      {"Mult_Eta", {200, 0., 200., 50, -6.5, 6.5}},
      {"Mult_Phi", {200, 0., 200., 50, -3.5, 3.5}},
      {"En_Time", {125, 0., 250., 200, -100., 100.}},
      {"Eta_Time", {50, -6.5, 6.5, 200, -100., 100.}},
      {"Phi_Time", {50, -3.5, 3.5, 200, -100., 100.}},
      {"Mult_Time", {200, 0., 200., 200, -100., 100.}},
  };
  const std::unordered_map<std::string, Range2D> vars2dTruth_ = {
      {"En_Eta", {125, 0., 250., 50, -6.5, 6.5}},
      {"En_Phi", {125, 0., 250., 50, -3.5, 3.5}},
      {"En_Mult", {125, 0., 250., 160, 0., 800.}},
      {"Eta_Phi", {50, -6.5, 6.5, 50, -3.5, 3.5}},
      {"Pt_Eta", {100, 0., 200., 50, -6.5, 6.5}},
      {"Pt_Phi", {100, 0., 200., 50, -3.5, 3.5}},
      {"Pt_Mult", {100, 0., 200., 160, 0., 800.}},
      {"Mult_Eta", {160, 0., 800., 50, -6.5, 6.5}},
      {"Mult_Phi", {160, 0., 800., 50, -3.5, 3.5}},
  };

  MonitorElement* h_nTruth_;
  MonitorElement* h_nPFClusters_;
  MonitorElement* h_nPFClustersAboveCut_;
  MonitorElement* h_recoToTruthScore_;
  MonitorElement* h_truthToRecoScore_;
  MonitorElement* h_truthToRecoShEnF_;
  MonitorElement* h_truthToRecoShEnF_Score_;
  MonitorElement* h_truthToRecoShEnF_En_;
  MonitorElement* h_truthToRecoShEnF_Mult_;
  MonitorElement* h_truthToRecoScore_En_;
  MonitorElement* h_truthToRecoScore_Mult_;

  UMap h_truth_, h2d_truth_, h_reco_, h2d_reco_, h2d_recoHits_;
  std::vector<UMap> h_truthMatched_, h_truthMulti_, h_truthSplitBrem_, h_truthSplitAlgo_;
  std::vector<UMap> h2d_truthMatched_, h2d_truthMulti_, h2d_truthSplitBrem_, h2d_truthSplitAlgo_, h2d_respBest_,
      h2d_respSum_;
  std::vector<UMap> h_recoMatched_, h_recoMulti_, h2d_recoMatched_, h2d_recoMulti_;
  std::vector<MonitorElement*> h_nTruthMatchedToOneReco_, h_nRecoMatchedToOneTruth_, h_splitClass_;
};

PFClusterTruthGraphTester::PFClusterTruthGraphTester(const edm::ParameterSet& iConfig)
    : geometryToken_(esConsumes()),
      rechitToken_(consumes<reco::PFRecHitCollection>(iConfig.getParameter<edm::InputTag>("Rechit"))),
      clusterToken_(consumes<reco::PFClusterCollection>(iConfig.getParameter<edm::InputTag>("RecoCluster"))),
      graphToken_(consumes<truth::Graph>(iConfig.getParameter<edm::InputTag>("TruthGraph"))),
      hitIndexToken_(consumes<truth::LogicalGraphHitIndex>(iConfig.getParameter<edm::InputTag>("HitIndex"))),
      targetsToken_(consumes<std::vector<unsigned int>>(iConfig.getParameter<edm::InputTag>("TruthTargets"))),
      eligibilityToken_(consumes<std::vector<unsigned int>>(iConfig.getParameter<edm::InputTag>("TruthEligibility"))),
      truthToRecoToken_(consumes<MapType>(iConfig.getParameter<edm::InputTag>("TruthToRecoMap"))),
      recoToTruthToken_(consumes<MapType>(iConfig.getParameter<edm::InputTag>("RecoToTruthMap"))),
      recoToTruthAllToken_(consumes<MapType>(iConfig.getParameter<edm::InputTag>("RecoToTruthAllMap"))),
      thresholds_(iConfig.getParameter<std::vector<double>>("assocScoreThresholds")),
      nThr_(thresholds_.size()),
      ptCut_(iConfig.getParameter<double>("ptCut")),
      etaCut_(iConfig.getParameter<double>("etaCut")),
      recoEnergyCut_(iConfig.getParameter<double>("recoEnergyCut")),
      doMatchByScore_(iConfig.getParameter<bool>("doMatchByScore")),
      requireZeroEligibility_(iConfig.getParameter<bool>("requireZeroEligibility")),
      responseMax_(iConfig.getParameter<double>("responseMax")),
      responseBins_(iConfig.getParameter<unsigned>("responseBins")),
      outFolder_(iConfig.getParameter<std::string>("outFolder")) {
  for (auto* v : {&h_truthMatched_,
                  &h_truthMulti_,
                  &h_truthSplitBrem_,
                  &h_truthSplitAlgo_,
                  &h2d_truthMatched_,
                  &h2d_truthMulti_,
                  &h2d_truthSplitBrem_,
                  &h2d_truthSplitAlgo_,
                  &h2d_recoMulti_,
                  &h2d_respBest_,
                  &h2d_respSum_,
                  &h_recoMatched_,
                  &h_recoMulti_,
                  &h2d_recoMatched_})
    v->resize(nThr_);
  h_nTruthMatchedToOneReco_.resize(nThr_);
  h_nRecoMatchedToOneTruth_.resize(nThr_);
  h_splitClass_.resize(nThr_);
}

std::string PFClusterTruthGraphTester::doubleToString(double x) {
  std::ostringstream result;
  result << std::setprecision(2) << x;
  std::string s = result.str();
  const auto pos = s.find('.');
  if (pos != std::string::npos)
    s.replace(pos, 1, "p");
  else
    s += "p0";
  return s;
}

void PFClusterTruthGraphTester::fill1D(UMap const& hists, Vals const& vals) {
  for (auto const& [var, me] : hists)
    if (auto it = vals.find(var); it != vals.end())
      me->Fill(it->second);
}

void PFClusterTruthGraphTester::fill2D(UMap const& hists, Vals const& vals) {
  for (auto const& [vars, me] : hists) {
    const auto sep = vars.find('_');
    auto x = vals.find(vars.substr(0, sep));
    auto y = vals.find(vars.substr(sep + 1));
    if (x != vals.end() && y != vals.end())
      me->Fill(x->second, y->second);
  }
}

PFClusterTruthGraphTester::UMap PFClusterTruthGraphTester::book1DSet(DQMStore::IBooker& ibook,
                                                                     std::string const& name,
                                                                     std::string const& title,
                                                                     auto const& ranges) const {
  UMap out;
  for (auto const& [var, r] : ranges) {
    auto const& [n, lo, hi] = r;
    out[var] = ibook.book1D(name + var, title + ";" + var, n, lo, hi);
  }
  return out;
}

PFClusterTruthGraphTester::UMap PFClusterTruthGraphTester::book2DSet(DQMStore::IBooker& ibook,
                                                                     std::string const& name,
                                                                     std::string const& title,
                                                                     auto const& ranges) const {
  UMap out;
  for (auto const& [vars, r] : ranges) {
    auto const& [nx, lox, hix, ny, loy, hiy] = r;
    const auto sep = vars.find('_');
    out[vars] = ibook.book2D(
        name + vars, title + ";" + vars.substr(0, sep) + ";" + vars.substr(sep + 1), nx, lox, hix, ny, loy, hiy);
  }
  return out;
}

void PFClusterTruthGraphTester::bookHistograms(DQMStore::IBooker& ibook, edm::Run const&, edm::EventSetup const&) {
  const std::string matching = doMatchByScore_ ? "MatchByScore" : "MatchByShEnF";
  const std::string folder = outFolder_ + "/TruthGraph/caloBoundary/" + matching + "/PFClusterValidation";
  ibook.setCurrentFolder(folder);

  h_nTruth_ = ibook.book1D("nTruth", "Number of truth objects;Number of truth objects per event", 100, 0, 100);
  h_nPFClusters_ = ibook.book1D("nPFClusters", "Number of PFClusters;Number of PFClusters per event", 100, 0, 100);
  h_nPFClustersAboveCut_ = ibook.book1D("nPFClustersAboveCut",
                                        "Number of PFClusters above the reco energy cut;Number of PFClusters per event",
                                        100,
                                        0,
                                        100);
  h_recoToTruthScore_ = ibook.book1D("recoToTruthScore", "recoToTruthScore;Reco #rightarrow Truth score", 51, 0, 1.02);
  h_truthToRecoScore_ = ibook.book1D("truthToRecoScore", "truthToRecoScore;Truth #rightarrow Reco score", 51, 0, 1.02);
  h_truthToRecoShEnF_ = ibook.book1D(
      "truthToRecoShEnF", "truthToRecoSharedEnergy;Truth #rightarrow Reco shared energy fraction", 51, 0, 1.02);
  h_truthToRecoShEnF_Score_ = ibook.book2D("truthToRecoShEnF_Score",
                                           "truthToRecoSharedEnergy_Score;Truth #rightarrow Reco shared energy "
                                           "fraction;Truth #rightarrow Reco score",
                                           51,
                                           0,
                                           1.02,
                                           51,
                                           0,
                                           1.02);
  h_truthToRecoShEnF_En_ = ibook.book2D("truthToRecoShEnF_En",
                                        "truthToRecoSharedEnergy vs Energy;Truth #rightarrow Reco shared energy "
                                        "fraction;Energy_{hits}",
                                        51,
                                        0,
                                        1.02,
                                        125,
                                        0.,
                                        250.);
  h_truthToRecoShEnF_Mult_ = ibook.book2D("truthToRecoShEnF_Mult",
                                          "truthToRecoSharedEnergy vs Multiplicity;Truth #rightarrow Reco shared "
                                          "energy fraction;Multiplicity",
                                          51,
                                          0,
                                          1.02,
                                          160,
                                          0.,
                                          800.);
  h_truthToRecoScore_En_ = ibook.book2D("truthToRecoScore_En",
                                        "truthToRecoScore vs Energy;Truth #rightarrow Reco score;Energy_{hits}",
                                        51,
                                        0,
                                        1.02,
                                        125,
                                        0.,
                                        250.);
  h_truthToRecoScore_Mult_ = ibook.book2D("truthToRecoScore_Mult",
                                          "truthToRecoScore vs Multiplicity;Truth #rightarrow Reco "
                                          "score;Multiplicity",
                                          51,
                                          0,
                                          1.02,
                                          160,
                                          0.,
                                          800.);

  h_truth_ = book1DSet(ibook, "Truth", "Truth objects", varsTruth_);
  h_reco_ = book1DSet(ibook, "Reco", "RecoClusters", varsReco_);
  h2d_truth_ = book2DSet(ibook, "Truth", "Truth objects", vars2dTruth_);
  h2d_reco_ = book2DSet(ibook, "Reco", "RecoClusters", vars2dReco_);
  h2d_recoHits_ = book2DSet(ibook, "RecoHitsInClusters", "RecoHitsInClusters", vars2dRecoHits_);

  for (unsigned ithr = 0; ithr < nThr_; ++ithr) {
    ibook.setCurrentFolder(folder + (doMatchByScore_ ? "/Score" : "/ShEnF") + doubleToString(thresholds_[ithr]));
    h_nTruthMatchedToOneReco_[ithr] =
        ibook.book1D("nTruthMatchedToOneReco",
                     "Number of truth objects matched to a RecoCluster;Number of truth objects;RecoClusters",
                     10,
                     0,
                     10);
    h_nRecoMatchedToOneTruth_[ithr] =
        ibook.book1D("nRecoMatchedToOneTruth",
                     "Number of RecoClusters matched to a truth object;Number of RecoClusters;Truth objects",
                     10,
                     0,
                     10);
    h_splitClass_[ithr] = ibook.book1D(
        "TruthSplitClass", "Extra clusters of split truth objects;0 = algorithmic, 1 = brem/conversion", 2, 0, 2);
    h_truthMatched_[ithr] = book1DSet(ibook, "TruthMatchedReco", "Truth objects matched to RecoClusters", varsTruth_);
    h_truthMulti_[ithr] =
        book1DSet(ibook, "TruthMultiMatchedReco", "Truth objects multi-matched to RecoClusters", varsTruth_);
    h_truthSplitBrem_[ithr] =
        book1DSet(ibook, "TruthSplitBrem", "Truth objects with a brem/conversion split cluster", varsTruth_);
    h_truthSplitAlgo_[ithr] =
        book1DSet(ibook, "TruthSplitAlgo", "Truth objects with an algorithmic split cluster", varsTruth_);
    h2d_truthMatched_[ithr] =
        book2DSet(ibook, "TruthMatchedReco", "Truth objects matched to RecoClusters", vars2dTruth_);
    h2d_truthMulti_[ithr] =
        book2DSet(ibook, "TruthMultiMatchedReco", "Truth objects multi-matched to RecoClusters", vars2dTruth_);
    h2d_truthSplitBrem_[ithr] =
        book2DSet(ibook, "TruthSplitBrem", "Truth objects with a brem/conversion split cluster", vars2dTruth_);
    h2d_truthSplitAlgo_[ithr] =
        book2DSet(ibook, "TruthSplitAlgo", "Truth objects with an algorithmic split cluster", vars2dTruth_);
    h_recoMatched_[ithr] = book1DSet(ibook, "RecoMatchedTruth", "RecoClusters matched to truth", varsReco_);
    h_recoMulti_[ithr] = book1DSet(ibook, "RecoMultiMatchedTruth", "RecoClusters multi-matched to truth", varsReco_);
    h2d_recoMatched_[ithr] = book2DSet(ibook, "RecoMatchedTruth", "RecoClusters matched to truth", vars2dReco_);
    h2d_recoMulti_[ithr] =
        book2DSet(ibook, "RecoMultiMatchedTruth", "RecoClusters multi-matched to truth", vars2dReco_);
    for (auto const& [var, r] : varsTruth_) {
      auto const& [n, lo, hi] = r;
      h2d_respBest_[ithr][var] = ibook.book2D(
          "ResponseBestE_" + var, "Response (best cluster) Energy;" + var, n, lo, hi, responseBins_, 0., responseMax_);
      h2d_respSum_[ithr][var] = ibook.book2D(
          "ResponseSumE_" + var, "Response (sum of clusters) Energy;" + var, n, lo, hi, responseBins_, 0., responseMax_);
    }
  }
}

PFClusterTruthGraphTester::Vals PFClusterTruthGraphTester::recoVals(reco::PFCluster const& c) {
  const double pt = c.energy() / std::cosh(c.eta());
  return {{"En", c.energy()},
          {"Pt", pt},
          {"PtLow", pt},
          {"Eta", c.eta()},
          {"Phi", c.phi()},
          {"Mult", static_cast<double>(c.size())},
          {"Time", c.time()}};
}

void PFClusterTruthGraphTester::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) {
  auto rechits = iEvent.getHandle(rechitToken_);
  auto clusters = iEvent.getHandle(clusterToken_);
  auto graph = iEvent.getHandle(graphToken_);
  auto hitIndex = iEvent.getHandle(hitIndexToken_);
  auto targets = iEvent.getHandle(targetsToken_);
  auto eligibility = iEvent.getHandle(eligibilityToken_);
  auto truthToRecoH = iEvent.getHandle(truthToRecoToken_);
  auto recoToTruthH = iEvent.getHandle(recoToTruthToken_);
  auto recoToTruthAllH = iEvent.getHandle(recoToTruthAllToken_);
  if (!rechits.isValid() || !clusters.isValid() || !graph.isValid() || !hitIndex.isValid() || !targets.isValid() ||
      !truthToRecoH.isValid() || !recoToTruthH.isValid() || !recoToTruthAllH.isValid()) {
    edm::LogPrint("PFClusterTruthGraphTester") << "Missing input product(s), event skipped.";
    return;
  }
  const auto& truthToReco = truthToRecoH->getMap();
  const auto& recoToTruth = recoToTruthH->getMap();
  const auto& recoToTruthAll = recoToTruthAllH->getMap();
  using Row = std::decay_t<decltype(truthToReco[0])>;
  static const Row kEmpty{};
  auto rowOf = [](auto const& map, size_t i) -> Row const& { return i < map.size() ? map[i] : kEmpty; };

  // Truth objects of the denominator that pass the selection
  truth::SubgraphHitView view(*hitIndex);
  std::unordered_map<uint32_t, Vals> truthObjs;
  std::vector<uint32_t> truthOrder;
  const bool haveElig = eligibility.isValid() && eligibility->size() == targets->size();
  for (size_t t = 0; t < targets->size(); ++t) {
    const uint32_t id = (*targets)[t];
    if (id >= graph->nParticles() || (requireZeroEligibility_ && haveElig && (*eligibility)[t] != 0))
      continue;
    const auto& p4 = graph->particles()[id].momentum;
    if (p4.pt() < ptCut_)
      continue;
    const auto cp = truth::Particle(&*graph, id).checkpoint(0);
    if (!cp)
      continue;
    const double eta = cp->position.Eta();
    if (std::abs(eta) > etaCut_)
      continue;
    double energy = 0.;
    unsigned nHits = 0;
    for (const auto& hit : view.subgraphHits(truth::HitChannel::Calo, id)) {  // coalesced per DetId
      if (DetId(hit.detId).det() == DetId::Ecal) {
        energy += hit.energy;
        ++nHits;
      }
    }
    if (energy <= 0.)
      continue;
    truthObjs[id] = {{"En", energy},
                     {"Pt", p4.pt()},
                     {"PtLow", p4.pt()},
                     {"Eta", eta},
                     {"Phi", p4.phi()},
                     {"Mult", static_cast<double>(nHits)}};
    truthOrder.push_back(id);
  }
  h_nTruth_->Fill(truthOrder.size());
  h_nPFClusters_->Fill(clusters->size());
  unsigned nAboveCut = 0;
  for (const auto& c : *clusters)
    if (c.energy() >= recoEnergyCut_)
      ++nAboveCut;
  h_nPFClustersAboveCut_->Fill(nAboveCut);

  // Efficiency, split and response, per truth object
  for (const uint32_t id : truthOrder) {
    const Vals& tv = truthObjs.at(id);
    fill1D(h_truth_, tv);
    fill2D(h2d_truth_, tv);

    // best first, as the associator wrote it
    std::vector<MapType::AssociationElementType> row;
    for (const auto& el : rowOf(truthToReco, id))
      if (el.index() < clusters->size())
        row.push_back(el);
    std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.score() < b.score(); });

    for (const auto& el : row) {
      h_truthToRecoScore_->Fill(el.score());
      h_truthToRecoShEnF_->Fill(el.sharedEnergy());
      h_truthToRecoShEnF_Score_->Fill(el.sharedEnergy(), el.score());
      h_truthToRecoShEnF_En_->Fill(el.sharedEnergy(), tv.at("En"));
      h_truthToRecoShEnF_Mult_->Fill(el.sharedEnergy(), tv.at("Mult"));
      h_truthToRecoScore_En_->Fill(el.score(), tv.at("En"));
      h_truthToRecoScore_Mult_->Fill(el.score(), tv.at("Mult"));
    }

    for (unsigned ithr = 0; ithr < nThr_; ++ithr) {
      std::vector<MapType::AssociationElementType> matched;
      for (const auto& el : row)
        if (passMatch(el, thresholds_[ithr]))
          matched.push_back(el);

      if (!matched.empty()) {
        fill1D(h_truthMatched_[ithr], tv);
        fill2D(h2d_truthMatched_[ithr], tv);

        // response of the best cluster and of the sum of all matched clusters
        double sumE = 0.;
        for (const auto& el : matched)
          sumE += (*clusters)[el.index()].energy();
        const double respBest = (*clusters)[matched.front().index()].energy() / tv.at("En");
        const double respSum = sumE / tv.at("En");
        for (auto const& [var, me] : h2d_respBest_[ithr])
          me->Fill(tv.at(var), respBest);
        for (auto const& [var, me] : h2d_respSum_[ithr])
          me->Fill(tv.at(var), respSum);

        if (matched.size() > 1) {
          fill1D(h_truthMulti_[ithr], tv);
          fill2D(h2d_truthMulti_[ithr], tv);
          // classify each extra cluster by its best particle among all candidates
          bool anyBrem = false, anyAlgo = false;
          for (size_t i = 1; i < matched.size(); ++i) {
            const auto& all = rowOf(recoToTruthAll, matched[i].index());
            const bool brem = !all.empty() && pfclustertruth::isBremOrConversion(*graph, id, all[0].index());
            (brem ? anyBrem : anyAlgo) = true;
            h_splitClass_[ithr]->Fill(brem ? 1 : 0);
          }
          if (anyBrem) {
            fill1D(h_truthSplitBrem_[ithr], tv);
            fill2D(h2d_truthSplitBrem_[ithr], tv);
          }
          if (anyAlgo) {
            fill1D(h_truthSplitAlgo_[ithr], tv);
            fill2D(h2d_truthSplitAlgo_[ithr], tv);
          }
        }
      }
      h_nRecoMatchedToOneTruth_[ithr]->Fill(matched.size());
    }
  }

  // Fakes and merges, per cluster
  std::unordered_map<uint32_t, const reco::PFRecHit*> hitById;
  for (const auto& rh : *rechits)
    hitById[rh.detId()] = &rh;
  const CaloGeometry& caloGeom = iSetup.getData(geometryToken_);

  for (unsigned c = 0; c < clusters->size(); ++c) {
    const auto& cluster = (*clusters)[c];
    const Vals rv = recoVals(cluster);
    const bool aboveCut = cluster.energy() >= recoEnergyCut_;
    if (aboveCut) {
      fill1D(h_reco_, rv);
      fill2D(h2d_reco_, rv);
    }

    for (const auto& haf : cluster.hitsAndFractions()) {
      const auto it = hitById.find(haf.first.rawId());
      if (it == hitById.end())
        continue;
      const GlobalPoint pos = caloGeom.getPosition(haf.first);
      const Vals hv = {
          {"En", it->second->energy()}, {"Eta", pos.eta()}, {"Phi", pos.phi()}, {"Time", it->second->time()}};
      fill2D(h2d_recoHits_, hv);
    }

    // reco-to-truth pairs with a selected truth object
    std::vector<MapType::AssociationElementType> pairs;
    for (const auto& el : rowOf(recoToTruth, c))
      if (truthObjs.count(el.index()))
        pairs.push_back(el);
    if (!aboveCut)
      continue;  // reco-side fake/merge histograms only use clusters above the cut
    for (const auto& el : pairs)
      h_recoToTruthScore_->Fill(el.score());

    for (unsigned ithr = 0; ithr < nThr_; ++ithr) {
      unsigned nTruthMatched = 0;
      for (const auto& el : pairs)
        if (el.score() < thresholds_[ithr])
          ++nTruthMatched;
      if (nTruthMatched > 0) {
        fill1D(h_recoMatched_[ithr], rv);
        fill2D(h2d_recoMatched_[ithr], rv);
        if (nTruthMatched > 1) {
          fill1D(h_recoMulti_[ithr], rv);
          fill2D(h2d_recoMulti_[ithr], rv);
        }
      }
      h_nTruthMatchedToOneReco_[ithr]->Fill(nTruthMatched);
    }
  }
}

void PFClusterTruthGraphTester::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<std::string>("outFolder", "HLT/ParticleFlow");
  desc.add<edm::InputTag>("Rechit", edm::InputTag("hltParticleFlowRecHitECALUnseeded"));
  desc.add<edm::InputTag>("RecoCluster", edm::InputTag("hltParticleFlowClusterECALUnseeded"));
  desc.add<edm::InputTag>("TruthGraph", edm::InputTag("truthLogicalGraphProducer"));
  desc.add<edm::InputTag>("HitIndex", edm::InputTag("truthLogicalGraphHitIndexProducer"));
  desc.add<edm::InputTag>("TruthTargets",
                          edm::InputTag("truthBranchTargetsCaloBoundary", "truthToRecoTargetsCaloBoundary"));
  desc.add<edm::InputTag>("TruthEligibility",
                          edm::InputTag("truthBranchTargetsCaloBoundary", "truthToRecoTargetsCaloBoundaryEligibility"));
  desc.add<edm::InputTag>(
      "TruthToRecoMap",
      edm::InputTag("truthBranchPFClusterCaloBoundary", "hltParticleFlowClusterECALUnseededTruthToReco"));
  desc.add<edm::InputTag>(
      "RecoToTruthMap",
      edm::InputTag("truthBranchPFClusterCaloBoundary", "hltParticleFlowClusterECALUnseededRecoToTruthFixed"));
  desc.add<edm::InputTag>(
      "RecoToTruthAllMap",
      edm::InputTag("truthBranchPFClusterAll", "hltParticleFlowClusterECALUnseededRecoToTruthFixed"));
  desc.add<std::vector<double>>("assocScoreThresholds", {0.1});
  desc.add<bool>("doMatchByScore", true);
  desc.add<bool>("requireZeroEligibility", true);
  desc.add<double>("ptCut", 0.1);
  desc.add<double>("etaCut", 1.479);
  desc.add<double>("recoEnergyCut", 1.0);
  desc.add<double>("responseMax", 3.0);
  desc.add<unsigned>("responseBins", 300);
  descriptions.addWithDefaultLabel(desc);
}

DEFINE_FWK_MODULE(PFClusterTruthGraphTester);
