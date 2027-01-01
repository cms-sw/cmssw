#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "CommonTools/UtilAlgos/interface/TFileService.h"

#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "SimDataFormats/CaloAnalysis/interface/CaloParticle.h"
#include "SimDataFormats/CaloAnalysis/interface/CaloParticleFwd.h"
#include "Geometry/CaloGeometry/interface/CaloSubdetectorGeometry.h"
#include "Geometry/CaloGeometry/interface/CaloCellGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"
#include "Geometry/CaloTopology/interface/CaloTopology.h"
#include "Geometry/CaloTopology/interface/EcalBarrelTopology.h"
#include "Geometry/CaloTopology/interface/EcalEndcapTopology.h"

#include "Geometry/CaloGeometry/interface/EZArrayFL.h"

#include "FWCore/ServiceRegistry/interface/Service.h"
#include "CommonTools/UtilAlgos/interface/TFileService.h"

#include "DataFormats/ParticleFlowReco/interface/PFRecHit.h"
#include "DataFormats/ParticleFlowReco/interface/PFRecHitFwd.h"
#include "SimDataFormats/CaloHit/interface/PCaloHit.h"
#include "DataFormats/ParticleFlowReco/interface/PFCluster.h"
#include "DataFormats/ParticleFlowReco/interface/PFClusterFwd.h"
#include "SimDataFormats/CaloAnalysis/interface/SimCluster.h"
#include "SimDataFormats/CaloAnalysis/interface/SimClusterFwd.h"
#include "SimDataFormats/Associations/interface/LayerClusterToSimClusterAssociator.h"
#include "SimDataFormats/Associations/interface/LayerClusterToCaloParticleAssociator.h"
#include "SimDataFormats/Associations/interface/TICLAssociationMap.h"
#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"
#include "PhysicsTools/TruthInfo/interface/SubgraphHitView.h"

#include <iostream>
#include <array>
#include "TTree.h"

class EcalGeometryAnalyzer : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit EcalGeometryAnalyzer(const edm::ParameterSet&);
  ~EcalGeometryAnalyzer() override {}

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void beginJob() override;
  void analyze(edm::Event const&, edm::EventSetup const&) override;
  void endJob() override {}
  double inBarrel(const DetId& id);
  bool needsAssociator(bool kinCuts, double respCut);
  void fillTruthSim(const edm::Event&, const reco::PFClusterCollection&);

  edm::ESGetToken<CaloGeometry, CaloGeometryRecord> caloGeomToken_;
  edm::EDGetTokenT<CaloParticleCollection> caloParticleToken_;
  edm::EDGetTokenT<reco::PFRecHitCollection> recHitToken_;
  edm::EDGetTokenT<std::vector<PCaloHit>> simHitToken_;
  edm::EDGetTokenT<reco::PFClusterCollection> recClusterToken_;
  edm::EDGetTokenT<SimClusterCollection> simClusterToken_;
  edm::EDGetTokenT<ticl::RecoToSimCollectionWithSimClustersT<reco::PFClusterCollection>> RecoToSimAssociatorToken_;
  edm::EDGetTokenT<ticl::SimToRecoCollectionWithSimClustersT<reco::PFClusterCollection>> SimToRecoAssociatorToken_;

  // truth-graph mode: the "Sim" side holds the caloBoundary objects (their EB hits) instead of SimClusters
  using TruthMap = ticl::TICLAssociationMap<ticl::mapWithSharedEnergyAndScore>;
  bool truthGraph_;
  edm::EDGetTokenT<truth::Graph> graphToken_;
  edm::EDGetTokenT<truth::LogicalGraphHitIndex> hitIndexToken_;
  edm::EDGetTokenT<std::vector<unsigned int>> truthTargetsToken_;
  edm::EDGetTokenT<TruthMap> truthToRecoToken_;

  bool kinematicCuts_;
  double enFracCut_;
  double ptCut_;
  double scoreCut_;
  double responseCut_;

  TTree *geomTree_, *eventTree_;

  unsigned crystalDetId_;
  float crystalCenterEta_;
  float crystalCenterPhi_;
  float crystalCorner0Eta_;
  float crystalCorner1Eta_;
  float crystalCorner2Eta_;
  float crystalCorner3Eta_;
  float crystalCorner0Phi_;
  float crystalCorner1Phi_;
  float crystalCorner2Phi_;
  float crystalCorner3Phi_;

  static constexpr std::array<std::string, 2> prefixes_ = {{"Reco", "Sim"}};
  unsigned eventId_;

  template <typename T>
  using UMap = std::unordered_map<std::string, T>;

  UMap<unsigned> nHits_;
  UMap<std::vector<unsigned>> detids_;
  UMap<std::vector<float>> energies_;

  UMap<std::vector<float>> clusterEnergies_;
  UMap<std::vector<float>> clusterEtas_;
  UMap<std::vector<float>> clusterPhis_;
  UMap<std::vector<unsigned>> clusterHitDetids_;
  UMap<std::vector<unsigned>> clusterHitClids_;
  UMap<std::vector<float>> clusterHitEnergies_;
  UMap<std::vector<float>> clusterHitFractions_;
};

EcalGeometryAnalyzer::EcalGeometryAnalyzer(const edm::ParameterSet& iConfig)
    : caloGeomToken_(esConsumes<CaloGeometry, CaloGeometryRecord>()),
      recHitToken_(consumes<reco::PFRecHitCollection>(iConfig.getParameter<edm::InputTag>("recHits"))),
      simHitToken_(consumes<std::vector<PCaloHit>>(iConfig.getParameter<edm::InputTag>("simHits"))),
      recClusterToken_(consumes<reco::PFClusterCollection>(iConfig.getParameter<edm::InputTag>("recClusters"))),
      truthGraph_(iConfig.getParameter<bool>("truthGraph")),
      kinematicCuts_(iConfig.getUntrackedParameter<bool>("kinematicCuts")),
      enFracCut_(iConfig.getUntrackedParameter<double>("enFracCut")),
      ptCut_(iConfig.getUntrackedParameter<double>("ptCut")),
      scoreCut_(iConfig.getUntrackedParameter<double>("scoreCut")),
      responseCut_(iConfig.getUntrackedParameter<double>("responseCut")) {
  edm::Service<TFileService> fs;
  geomTree_ = fs->make<TTree>("Geometry", "Geometry data");
  eventTree_ = fs->make<TTree>("Event", "Event data");

  assert(enFracCut_ >= 0.);
  assert(ptCut_ >= 0.);
  assert(scoreCut_ >= 0. && scoreCut_ <= 1.);
  assert(responseCut_ >= 0.);

  if (truthGraph_) {
    graphToken_ = consumes<truth::Graph>(iConfig.getParameter<edm::InputTag>("truthGraphSrc"));
    hitIndexToken_ = consumes<truth::LogicalGraphHitIndex>(iConfig.getParameter<edm::InputTag>("hitIndex"));
    truthTargetsToken_ = consumes<std::vector<unsigned int>>(iConfig.getParameter<edm::InputTag>("truthTargets"));
    if (needsAssociator(kinematicCuts_, responseCut_))
      truthToRecoToken_ = consumes<TruthMap>(iConfig.getParameter<edm::InputTag>("truthToReco"));
    return;
  }
  caloParticleToken_ = consumes<CaloParticleCollection>(iConfig.getParameter<edm::InputTag>("caloParticles"));
  simClusterToken_ = consumes<SimClusterCollection>(iConfig.getParameter<edm::InputTag>("simClusters"));

  // this cut avoids the need to have associator information in the event if
  // it is not needed
  if (needsAssociator(kinematicCuts_, responseCut_)) {
    SimToRecoAssociatorToken_ = consumes<ticl::SimToRecoCollectionWithSimClustersT<reco::PFClusterCollection>>(
        iConfig.getParameter<edm::InputTag>("clusterAssociator"));
  }
}

void EcalGeometryAnalyzer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("caloParticles", edm::InputTag("mix", "MergedCaloTruth"));
  desc.add<edm::InputTag>("recHits", edm::InputTag("hltParticleFlowRecHitECALUnseeded"));
  desc.add<edm::InputTag>("simHits", edm::InputTag("g4SimHits", "EcalHitsEB"));
  desc.add<edm::InputTag>("recClusters", edm::InputTag("hltParticleFlowClusterECALUnseeded"));
  desc.add<edm::InputTag>("simClusters", edm::InputTag("mix", "MergedCaloTruth"));
  desc.add<bool>("truthGraph", false);
  desc.add<edm::InputTag>("truthGraphSrc", edm::InputTag("truthLogicalGraphProducer"));
  desc.add<edm::InputTag>("hitIndex", edm::InputTag("truthLogicalGraphHitIndexProducer"));
  desc.add<edm::InputTag>("truthTargets",
                          edm::InputTag("hltPFTruthTargetsCaloBoundary", "truthToRecoTargetsCaloBoundary"));
  desc.addOptional<edm::InputTag>(
      "truthToReco",
      edm::InputTag("hltPFTruthAssociatorCaloBoundary", "hltParticleFlowClusterECALUnseededTruthToReco"));
  desc.addUntracked<bool>("kinematicCuts", false);
  desc.addUntracked<double>("enFracCut", 0.01);
  desc.addUntracked<double>("ptCut", 0.1);
  desc.addUntracked<double>("scoreCut", 1.);
  desc.addUntracked<double>("responseCut", 0.);
  desc.addOptional<edm::InputTag>("clusterAssociator", edm::InputTag("hltPFClusterSimClusterAssociationProducerECAL"));
  descriptions.add("ecalGeometryAnalyzer", desc);
}

void EcalGeometryAnalyzer::beginJob() {
  geomTree_->Branch("crystalDetId", &crystalDetId_);
  geomTree_->Branch("crystalCenterEta", &crystalCenterEta_);
  geomTree_->Branch("crystalCenterPhi", &crystalCenterPhi_);
  geomTree_->Branch("crystalCorner0Eta", &crystalCorner0Eta_);
  geomTree_->Branch("crystalCorner1Eta", &crystalCorner1Eta_);
  geomTree_->Branch("crystalCorner2Eta", &crystalCorner2Eta_);
  geomTree_->Branch("crystalCorner3Eta", &crystalCorner3Eta_);
  geomTree_->Branch("crystalCorner0Phi", &crystalCorner0Phi_);
  geomTree_->Branch("crystalCorner1Phi", &crystalCorner1Phi_);
  geomTree_->Branch("crystalCorner2Phi", &crystalCorner2Phi_);
  geomTree_->Branch("crystalCorner3Phi", &crystalCorner3Phi_);

  eventTree_->Branch("eventId", &eventId_);

  for (auto& prefix : prefixes_) {
    eventTree_->Branch(("nHits" + prefix).c_str(), &nHits_[prefix]);
    eventTree_->Branch(("detids" + prefix).c_str(), &detids_[prefix]);
    eventTree_->Branch(("energies" + prefix).c_str(), &energies_[prefix]);

    eventTree_->Branch(("clusterEnergies" + prefix).c_str(), &clusterEnergies_[prefix]);
    eventTree_->Branch(("clusterEtas" + prefix).c_str(), &clusterEtas_[prefix]);
    eventTree_->Branch(("clusterPhis" + prefix).c_str(), &clusterPhis_[prefix]);
    eventTree_->Branch(("clusterHitDetids" + prefix).c_str(), &clusterHitDetids_[prefix]);
    eventTree_->Branch(("clusterHitClids" + prefix).c_str(), &clusterHitClids_[prefix]);
    eventTree_->Branch(("clusterHitEnergies" + prefix).c_str(), &clusterHitEnergies_[prefix]);
    eventTree_->Branch(("clusterHitFractions" + prefix).c_str(), &clusterHitFractions_[prefix]);
  }
}

// check the detid lies in the ECAL barrel
double EcalGeometryAnalyzer::inBarrel(const DetId& id) {
  return id.det() == DetId::Ecal && id.subdetId() == EcalBarrel;
}

bool EcalGeometryAnalyzer::needsAssociator(bool kinCuts, double respCut) { return kinCuts || respCut > 0.; }

void EcalGeometryAnalyzer::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) {
  // Get the ECAL geometry
  const auto& caloGeom = iSetup.getData(caloGeomToken_);
  const auto& barrelGeom = caloGeom.getSubdetectorGeometry(DetId::Ecal, EcalBarrel);
  const std::vector<DetId> detids = barrelGeom->getValidDetIds();

  // Reset vector variables
  for (auto& prefix : prefixes_) {
    detids_[prefix].clear();
    energies_[prefix].clear();

    clusterEnergies_[prefix].clear();
    clusterEtas_[prefix].clear();
    clusterPhis_[prefix].clear();
    clusterHitEnergies_[prefix].clear();
    clusterHitFractions_[prefix].clear();
    clusterHitDetids_[prefix].clear();
    clusterHitClids_[prefix].clear();
  }

  unsigned eventId = iEvent.id().event();
  eventId_ = eventId;

  // Geometry fill
  if (eventId == 1) {
    for (auto& did : detids) {
      if (did.subdetId() != EcalBarrel) {
        throw std::runtime_error("Error");
        continue;
      }

      const CaloCellGeometry* cellGeom = barrelGeom->getGeometry(did);
      crystalDetId_ = did.rawId();
      crystalCenterEta_ = cellGeom->getPosition().eta();
      crystalCenterPhi_ = cellGeom->getPosition().phi();

      const EZArrayFL<GlobalPoint> corners = cellGeom->getCorners();
      crystalCorner0Eta_ = corners[0].eta();
      crystalCorner1Eta_ = corners[1].eta();
      crystalCorner2Eta_ = corners[2].eta();
      crystalCorner3Eta_ = corners[3].eta();
      crystalCorner0Phi_ = corners[0].phi();
      crystalCorner1Phi_ = corners[1].phi();
      crystalCorner2Phi_ = corners[2].phi();
      crystalCorner3Phi_ = corners[3].phi();

      geomTree_->Fill();
    }
  }  // if (eventId == 1)

  edm::Handle<reco::PFRecHitCollection> recHits_;
  iEvent.getByToken(recHitToken_, recHits_);
  if (!recHits_.isValid()) {
    edm::LogInfo("EcalGeometryAnalyzer") << "Input recHit collection not found.";
    return;
  }
  edm::Handle<std::vector<PCaloHit>> simHits_;
  iEvent.getByToken(simHitToken_, simHits_);
  if (!simHits_.isValid()) {
    edm::LogInfo("EcalGeometryAnalyzer") << "Input simHit collection not found.";
    return;
  }
  edm::Handle<reco::PFClusterCollection> recClusters_;
  iEvent.getByToken(recClusterToken_, recClusters_);
  if (!recClusters_.isValid()) {
    edm::LogInfo("EcalGeometryAnalyzer") << "Input recCluster collection not found.";
    return;
  }
  edm::Handle<SimClusterCollection> simClusters_;
  edm::Handle<CaloParticleCollection> caloParticles_;
  if (!truthGraph_) {
    iEvent.getByToken(simClusterToken_, simClusters_);
    if (!simClusters_.isValid()) {
      edm::LogInfo("EcalGeometryAnalyzer") << "Input simCluster collection not found.";
      return;
    }
    iEvent.getByToken(caloParticleToken_, caloParticles_);
    if (!caloParticles_.isValid()) {
      edm::LogPrint("EcalGeometryAnalyzer") << "Input CaloParticle collection not found.";
      return;
    }
  }

  const CaloParticleCollection noCaloParticles;
  const SimClusterCollection noSimClusters;
  const auto& caloParticles = truthGraph_ ? noCaloParticles : *caloParticles_;
  const auto& recHits = *recHits_;
  const auto& simHits = *simHits_;
  const auto& recClusters = *recClusters_;
  const auto& simClusters = truthGraph_ ? noSimClusters : *simClusters_;

  // Sim to Reco associator
  edm::Handle<ticl::SimToRecoCollectionWithSimClustersT<reco::PFClusterCollection>> SimToRecoAssociatorCollection;
  ticl::SimToRecoCollectionWithSimClustersT<reco::PFClusterCollection> simToRecoAssoc;
  if (!truthGraph_ && needsAssociator(kinematicCuts_, responseCut_)) {
    iEvent.getByToken(SimToRecoAssociatorToken_, SimToRecoAssociatorCollection);
    if (!SimToRecoAssociatorCollection.isValid()) {
      edm::LogPrint("EcalGeometryAnalyzer") << "Input clusterAssociator SimToReco collection not found.";
      return;
    }
    simToRecoAssoc = *SimToRecoAssociatorCollection;
  } else {
    simToRecoAssoc = ticl::SimToRecoCollectionWithSimClustersT<reco::PFClusterCollection>();
  }

  // Build map linking each sim cluster to the energy of their mother calo particle
  std::unordered_map<uint, double> simClusterToCPEnergyMap;
  for (unsigned int cpId = 0; cpId < caloParticles.size(); ++cpId) {
    // Fill map: for each simCluster, the energy of the caloParticle computed as the sum of all simClusters arising from it
    double energySumSimHits = 0;
    for (const auto& scRef : caloParticles[cpId].simClusters()) {
      auto const& sc = *(scRef);
      for (auto hit_energy : sc.hits_and_energies()) {
        energySumSimHits += hit_energy.second;
      }
    }
    for (const auto& scRef : caloParticles[cpId].simClusters()) {
      simClusterToCPEnergyMap[scRef.key()] = energySumSimHits;
    }
  }

  // Event fill before any cuts
  nHits_["Reco"] = recHits.size();
  for (auto& rechit : recHits) {
    DetId id(rechit.detId());
    if (!inBarrel(id))
      continue;
    detids_["Reco"].push_back(rechit.detId());
    energies_["Reco"].push_back(rechit.energy());
  }

  nHits_["Sim"] = simHits.size();
  for (auto& simhit : simHits) {
    DetId id(simhit.id());
    if (!inBarrel(id))
      continue;
    detids_["Sim"].push_back(simhit.id());
    energies_["Sim"].push_back(simhit.energy());
  }

  // reco clusters
  unsigned recClusterCounter = 0;
  for (auto& rcl : recClusters) {
    // properties of the clusters
    clusterEnergies_["Reco"].push_back(rcl.energy());
    clusterEtas_["Reco"].push_back(rcl.eta());
    clusterPhis_["Reco"].push_back(rcl.phi());

    recClusterCounter++;

    for (auto const& rechit : rcl.recHitFractions()) {
      const auto& ref = rechit.recHitRef();
      DetId clhitId(ref->detId());
      if (!inBarrel(clhitId))
        continue;

      clusterHitDetids_["Reco"].push_back(clhitId);
      clusterHitClids_["Reco"].push_back(recClusterCounter);
      clusterHitEnergies_["Reco"].push_back(ref->energy());
      clusterHitFractions_["Reco"].push_back(rechit.fraction());
    }
  }

  if (truthGraph_) {
    fillTruthSim(iEvent, recClusters);
    eventTree_->Fill();
    return;
  }

  // sim clusters

  /* remove the event if no sim cluster is matched to a reco cluster
	 with a response higher than "responseCut"
  */
  bool passResponseMatch = false;
  if (needsAssociator(kinematicCuts_, responseCut_)) {
    for (unsigned int simId = 0; simId < simClusters.size(); ++simId) {
      const edm::Ref<SimClusterCollection> simClusterRef(simClusters_, simId);
      const auto& simToRecoIt = simToRecoAssoc.find(simClusterRef);
      if (simToRecoIt == simToRecoAssoc.end())
        continue;
      const auto& simToRecoMatched = simToRecoIt->val;
      if (simToRecoMatched.empty())
        continue;

      for (const auto& recoPair : simToRecoMatched) {
        auto recoId = recoPair.first.index();
        double response = recClusters[recoId].energy() / simClusters[simId].energy();
        if (response >= responseCut_) {
          passResponseMatch = true;
          break;
        }
      }

      if (passResponseMatch)
        break;
    }
  } else {
    passResponseMatch = true;
  }

  unsigned simClusterCounter = 0;
  for (unsigned int simId = 0; simId < simClusters.size(); ++simId) {
    if (!passResponseMatch)
      break;

    auto& scl = simClusters[simId];
    if (kinematicCuts_) {
      double energySumSimHits = 0;
      for (auto hit_energy : scl.hits_and_energies()) {
        energySumSimHits += hit_energy.second;
      }

      // apply cut on energy fraction
      // (sim cluster energy wrt all sim clusters from same calo particle)
      double SimClusterToCPEnergyFraction = energySumSimHits / simClusterToCPEnergyMap[simId];
      if (SimClusterToCPEnergyFraction < enFracCut_)
        continue;
      // apply cut on pt of the sim track
      if (simClusters[simId].pt() < ptCut_)
        continue;

      // filter all sim clusters produced by a sim track which crossed the
      // tracker/calorimeter boundary outside the barrel
      auto const scTrack = simClusters[simId].g4Tracks()[0];
      const math::XYZTLorentzVectorF& pos = scTrack.getPositionAtBoundary();
      auto const simTrackEtaAtBoundary = pos.Eta();
      if (abs(simTrackEtaAtBoundary) > 1.48)  // simTrack does not cross the barrel
        continue;

      const edm::Ref<SimClusterCollection> simClusterRef(simClusters_, simId);
      const auto& simToRecoIt = simToRecoAssoc.find(simClusterRef);
      if (simToRecoIt == simToRecoAssoc.end())
        continue;
      const auto& simToRecoMatched = simToRecoIt->val;
      if (simToRecoMatched.empty())
        continue;

      // remove the cluster (not the event!)
      // if the sim cluster is not matched to a reco cluster
      // with a score lower than "scoreCut"
      bool passScoreMatch = false;
      for (const auto& recoPair : simToRecoMatched) {
        if (recoPair.second.second <= scoreCut_) {
          passScoreMatch = true;
          break;
        }
      }
      if (!passScoreMatch)
        continue;
    }

    // properties of the clusters
    clusterEnergies_["Sim"].push_back(scl.energy());
    clusterEtas_["Sim"].push_back(scl.eta());
    clusterPhis_["Sim"].push_back(scl.phi());

    simClusterCounter++;

    // properties of the hits in each cluster
    const auto& hits_fractions = scl.hits_and_fractions();
    const auto& hits_energies = scl.hits_and_energies();

    auto itF = hits_fractions.begin();
    auto itE = hits_energies.begin();
    for (; itF != hits_fractions.end() && itE != hits_energies.end(); ++itF, ++itE) {
      DetId clhitId(itF->first);
      if (!inBarrel(clhitId))
        continue;
      clusterHitDetids_["Sim"].push_back(clhitId);
      clusterHitClids_["Sim"].push_back(simClusterCounter);
      clusterHitEnergies_["Sim"].push_back(itE->second);
      clusterHitFractions_["Sim"].push_back(itF->second);
    }
  }

  eventTree_->Fill();
}

// "Sim" side from the truth graph: one cluster per caloBoundary object, made of its EB subgraph hits
void EcalGeometryAnalyzer::fillTruthSim(const edm::Event& iEvent, const reco::PFClusterCollection& recClusters) {
  const auto& graph = iEvent.get(graphToken_);
  truth::SubgraphHitView view(iEvent.get(hitIndexToken_));
  const auto& targets = iEvent.get(truthTargetsToken_);
  const TruthMap* truthToReco = nullptr;
  if (needsAssociator(kinematicCuts_, responseCut_))
    truthToReco = &iEvent.get(truthToRecoToken_);

  struct Object {
    uint32_t id;
    double energy, eta, phi, pt;
    std::vector<std::pair<unsigned, float>> hits;
  };
  std::vector<Object> objects;
  for (const uint32_t id : targets) {
    if (id >= graph.nParticles())
      continue;
    const auto cp = truth::Particle(&graph, id).checkpoint(0);
    if (!cp)
      continue;
    Object obj{
        id, 0., cp->position.Eta(), graph.particles()[id].momentum.phi(), graph.particles()[id].momentum.pt(), {}};
    for (const auto& hit : view.subgraphHits(truth::HitChannel::Calo, id)) {
      if (inBarrel(DetId(hit.detId))) {
        obj.energy += hit.energy;
        obj.hits.emplace_back(hit.detId, hit.energy);
      }
    }
    if (obj.energy > 0.)
      objects.push_back(std::move(obj));
  }

  // fraction of a cell energy that belongs to the object, as the SimCluster hit fraction
  std::unordered_map<unsigned, double> cellEnergy;
  for (const auto& obj : objects)
    for (const auto& [detId, energy] : obj.hits)
      cellEnergy[detId] += energy;

  const auto& row = [&](uint32_t id) -> const TruthMap::Type::value_type& {
    static const TruthMap::Type::value_type empty;
    return id < truthToReco->size() ? (*truthToReco)[id] : empty;
  };

  // event-level response cut, as in the legacy mode
  bool passResponseMatch = !needsAssociator(kinematicCuts_, responseCut_) || responseCut_ <= 0.;
  if (!passResponseMatch) {
    for (const auto& obj : objects)
      for (const auto& el : row(obj.id))
        if (el.index() < recClusters.size() && recClusters[el.index()].energy() / obj.energy >= responseCut_)
          passResponseMatch = true;
  }

  unsigned counter = 0;
  for (const auto& obj : objects) {
    if (!passResponseMatch)
      break;
    if (kinematicCuts_) {
      if (obj.pt < ptCut_ || std::abs(obj.eta) > 1.48)
        continue;
      bool passScore = false;
      for (const auto& el : row(obj.id))
        passScore |= el.score() <= scoreCut_;
      if (!passScore)
        continue;
    }
    clusterEnergies_["Sim"].push_back(obj.energy);
    clusterEtas_["Sim"].push_back(obj.eta);
    clusterPhis_["Sim"].push_back(obj.phi);
    ++counter;
    for (const auto& [detId, energy] : obj.hits) {
      clusterHitDetids_["Sim"].push_back(detId);
      clusterHitClids_["Sim"].push_back(counter);
      clusterHitEnergies_["Sim"].push_back(energy);
      clusterHitFractions_["Sim"].push_back(energy / cellEnergy[detId]);
    }
  }
}

DEFINE_FWK_MODULE(EcalGeometryAnalyzer);
