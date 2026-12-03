#include "Validation/EventGenerator/interface/TTbarSpinCorrHepMCAnalyzer.h"
#include "Validation/EventGenerator/interface/DQMHelper.h"
//
// constructors and destructor
//
TTbarSpinCorrHepMCAnalyzer::TTbarSpinCorrHepMCAnalyzer(const edm::ParameterSet& iConfig)
    : genEventInfoProductTag_(iConfig.getParameter<edm::InputTag>("genEventInfoProductTag")),
      genParticlesTag_(iConfig.getParameter<edm::InputTag>("genParticlesTag")) {
  genEventInfoProductTagToken_ = consumes<GenEventInfoProduct>(genEventInfoProductTag_);
  if (genEventInfoProductTag_ == edm::InputTag("generator"))
    slimmedGenEventInfoToken_ = consumes<GenEventInfoProduct>(edm::InputTag("genWeights"));
  genParticlesTagToken_ = consumes<reco::GenParticleCollection>(genParticlesTag_);
}

TTbarSpinCorrHepMCAnalyzer::~TTbarSpinCorrHepMCAnalyzer() {}

//
// member functions
//

// ------------ method called for each event  ------------
void TTbarSpinCorrHepMCAnalyzer::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) {
  using namespace edm;

  // --- the MC weights ---
  Handle<GenEventInfoProduct> evt_info;
  if (!iEvent.getByToken(genEventInfoProductTagToken_, evt_info) && !slimmedGenEventInfoToken_.isUninitialized())
    iEvent.getByToken(slimmedGenEventInfoToken_, evt_info);
  if (evt_info.failedToGet())
    return;

  weight = evt_info->weight();

  // --- get genParticles ---
  Handle<reco::GenParticleCollection> genParticles;
  iEvent.getByToken(genParticlesTagToken_, genParticles);

  const reco::GenParticle* _lepton(nullptr);
  const reco::GenParticle* _leptonBar(nullptr);

  bool hasTop(false), hasTopbar(false);
  for (size_t i = 0; i < genParticles->size(); ++i) {
    const reco::GenParticle& p = (*genParticles)[i];
    if (p.pdgId() == 6)
      hasTop = true;
    if (p.pdgId() == -6)
      hasTopbar = true;
  }

  if (hasTop && hasTopbar) {
    // --- get status 3 leptons
    for (size_t i = 0; i < genParticles->size(); ++i) {
      const reco::GenParticle& p = (*genParticles)[i];
      if ((p.pdgId() == 11 || p.pdgId() == 13 || p.pdgId() == 15) && p.status() == 3) {
        _lepton = &p;
      }
      if ((p.pdgId() == -11 || p.pdgId() == -13 || p.pdgId() == -15) && p.status() == 3) {
        _leptonBar = &p;
      }

      if (_lepton && _leptonBar)
        break;
    }

    if (_lepton && _leptonBar) {
      const math::XYZTLorentzVector& lepton = _lepton->p4();
      const math::XYZTLorentzVector& leptonBar = _leptonBar->p4();

      double deltaPhi = fabs(TVector2::Phi_mpi_pi(lepton.phi() - leptonBar.phi()));
      _h_deltaPhi->Fill(deltaPhi, weight);

      double asym = (deltaPhi > CLHEP::halfpi) ? 0.5 : -0.5;
      _h_asym->Fill(asym, weight);

      math::XYZTLorentzVector llpair = lepton + leptonBar;

      double llpairPt = llpair.pt();
      _h_llpairPt->Fill(llpairPt, weight);

      double llpairM = llpair.M();
      _h_llpairM->Fill(llpairM, weight);
    }
    nEvt->Fill(0.5, weight);
  }
}

// ------------ method called once each job just before starting event loop  ------------
void TTbarSpinCorrHepMCAnalyzer::bookHistograms(DQMStore::IBooker& i, edm::Run const&, edm::EventSetup const&) {
  ///Setting the DQM top directories
  std::string dir = "Generator/";
  dir += "TTbarSpinCorr";
  DQMHelper dqm(&i);
  i.setCurrentFolder(dir);

  // Number of analyzed events
  nEvt = dqm.book1dHisto("nEvt", "n analyzed Events", 1, 0., 1., "bin", "Number of Events");
  _h_asym = dqm.book1dHisto("TTbar_asym", "Asymmetr", 2, -1., 1., "Asymmetry", "Number of Events");
  _h_deltaPhi =
      dqm.book1dHisto("TTbar_deltaPhi", "#Delta#phi(ll)", 320, 0, 3.2, "#Delta#phi_{ll} (rad)", "Number of Events");
  _h_llpairPt = dqm.book1dHisto(
      "TTbar_llpairPt", "Lepton pair transverse momentum", 1000, 0, 1000, "p_{T}^{ll} (GeV)", "Number of Events");
  _h_llpairM =
      dqm.book1dHisto("TTbar_llpairM", "Lepton pair invariant mass", 1000, 0, 1000, "M_{ll} (GeV)", "Number of Events");
}
