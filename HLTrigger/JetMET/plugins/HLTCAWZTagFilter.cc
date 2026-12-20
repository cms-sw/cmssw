#include <memory>
#include <vector>
#include <sstream>
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/BTauReco/interface/CATopJetTagInfo.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "DataFormats/JetReco/interface/BasicJet.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/Candidate/interface/CompositeCandidate.h"
#include "DataFormats/HLTReco/interface/TriggerTypeDefs.h"
#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include <Math/VectorUtil.h>

// system include files

// user include files

class CAWZJetHelperUser {
public:
  CAWZJetHelperUser(double massdropcut) : massdropcut_(massdropcut) {}

  reco::CATopJetProperties operator()(reco::Jet const& ihardJet) const;

protected:
  double massdropcut_;
};

//
// class declaration
//

class HLTCAWZTagFilter : public HLTFilter {
public:
  explicit HLTCAWZTagFilter(const edm::ParameterSet&);
  ~HLTCAWZTagFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event&,
                 const edm::EventSetup&,
                 trigger::TriggerFilterObjectWithRefs& filterobject) const override;

private:
  // ----------member data ---------------------------

  edm::InputTag src_;
  edm::InputTag pfsrc_;
  const edm::EDGetTokenT<reco::BasicJetCollection> inputToken_;
  const edm::EDGetTokenT<reco::PFJetCollection> inputPFToken_;
  double minWMass_;
  double maxWMass_;
  double massdropcut_;
};

inline reco::CATopJetProperties CAWZJetHelperUser::operator()(reco::Jet const& ihardJet) const {
  reco::CATopJetProperties properties;
  // Get subjets
  reco::Jet::Constituents subjets = ihardJet.getJetConstituents();
  properties.nSubJets = subjets.size();  // number of subjets
  properties.wMass = 999999.;            // best W mass
  properties.topMass = 999999.;
  properties.minMass = -1;

  if (properties.nSubJets == 2) {
    sort(subjets.begin(), subjets.end(), [](auto const& t1, auto const& t2) { return t1->pt() > t2->pt(); });

    reco::Jet::Constituent icandJet = subjets[0];

    reco::Candidate::LorentzVector isubJet = icandJet->p4();
    double imass = isubJet.mass();
    double imw = ihardJet.mass();

    if (imass / imw < massdropcut_) {
      // Get the candidate mass
      properties.wMass = imw;
    }
  }

  return properties;
}

// -*- C++ -*-
//
// Package:    HLTCAWZTagFilter
// Class:      HLTCAWZTagFilter
//
/**\class HLTCAWZTagFilter HLTCAWZTagFilter.cc UserCode/HLTCAWZTagFilter/plugins/HLTCAWZTagFilter.cc

 Description: [one line class summary]

 Implementation:
     [Notes on implementation]
*/
//
// Original Author:  dylan rankin
//         Created:  Wed, 17 Jul 2013 22:11:30 GMT
// $Id$
//
//

using namespace std;
using namespace reco;
using namespace edm;

//
// constructors and destructor
//

HLTCAWZTagFilter::HLTCAWZTagFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      src_(iConfig.getParameter<edm::InputTag>("src")),
      pfsrc_(iConfig.getParameter<edm::InputTag>("pfsrc")),
      inputToken_(consumes<reco::BasicJetCollection>(src_)),
      inputPFToken_(consumes<reco::PFJetCollection>(pfsrc_)) {
  minWMass_ = iConfig.getParameter<double>("minWMass");
  maxWMass_ = iConfig.getParameter<double>("maxWMass");
  massdropcut_ = iConfig.getParameter<double>("massdropcut");
}

HLTCAWZTagFilter::~HLTCAWZTagFilter() = default;

void HLTCAWZTagFilter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<double>("maxWMass", 130.);
  desc.add<double>("minWMass", 60.);
  desc.add<double>("massdropcut", 0.4);
  desc.add<edm::InputTag>("src", edm::InputTag("hltParticleFlow"));
  desc.add<edm::InputTag>("pfsrc", edm::InputTag("selectedPFJets"));
  desc.add<int>("triggerType", trigger::TriggerJet);
  descriptions.add("hltCA8WZTagFilter", desc);
}

// ------------ method called to for each event  ------------

bool HLTCAWZTagFilter::hltFilter(edm::Event& iEvent,
                                 const edm::EventSetup& iSetup,
                                 trigger::TriggerFilterObjectWithRefs& filterobject) const {
  // Get the input list of basic jets corresponding to the hard jets
  Handle<reco::BasicJetCollection> pBasicJets;
  iEvent.getByToken(inputToken_, pBasicJets);

  //get corresponding pf jets
  Handle<reco::PFJetCollection> pfJets;
  iEvent.getByToken(inputPFToken_, pfJets);

  //add filter object
  if (saveTags()) {
    filterobject.addCollectionTag(pfsrc_);
  }

  //initialize the properties
  CAWZJetHelperUser helper(massdropcut_);
  CATopJetProperties properties;

  // Now loop over the hard jets and do kinematic cuts
  auto ihardJet = pBasicJets->begin(), ihardJetEnd = pBasicJets->end();
  auto ipfJet = pfJets->begin();
  bool pass = false;

  for (; ihardJet != ihardJetEnd; ++ihardJet, ++ipfJet) {
    //if (ihardJet->pt() < 150) continue;

    // Get properties
    properties = helper((reco::Jet&)*ihardJet);

    if (properties.nSubJets != 2 || properties.wMass < minWMass_ || properties.wMass > maxWMass_)
      continue;
    else {
      // Get a ref to the hard jet
      reco::PFJetRef ref = reco::PFJetRef(pfJets, distance(pfJets->begin(), ipfJet));
      //add ref to event
      filterobject.addObject(trigger::TriggerJet, ref);
      pass = true;
    }

  }  // end loop over hard jets

  return pass;
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTCAWZTagFilter);
