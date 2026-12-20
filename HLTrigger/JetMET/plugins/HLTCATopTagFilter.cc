#include <memory>
#include <vector>
#include <sstream>
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/PluginManager/interface/ModuleDef.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "DataFormats/BTauReco/interface/CATopJetTagInfo.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "DataFormats/Math/interface/deltaR.h"
#include "DataFormats/JetReco/interface/BasicJet.h"
#include "DataFormats/Candidate/interface/CompositeCandidate.h"
#include "DataFormats/HLTReco/interface/TriggerTypeDefs.h"
#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include <Math/VectorUtil.h>

// system include files

// user include files

class CATopJetHelperUser {
public:
  CATopJetHelperUser(double TopMass) : TopMass_(TopMass) {}

  reco::CATopJetProperties operator()(reco::Jet const& ihardJet) const;

protected:
  double TopMass_;
};

struct GreaterByPtCandPtrUser {
  bool operator()(const edm::Ptr<reco::Candidate>& t1, const edm::Ptr<reco::Candidate>& t2) const {
    return t1->pt() > t2->pt();
  }
};

//
// class declaration
//

class HLTCATopTagFilter : public HLTFilter {
public:
  explicit HLTCATopTagFilter(const edm::ParameterSet&);
  ~HLTCATopTagFilter() override;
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
  double TopMass_;
  double minTopMass_;
  double maxTopMass_;
  double minMinMass_;
};

inline reco::CATopJetProperties CATopJetHelperUser::operator()(reco::Jet const& ihardJet) const {
  reco::CATopJetProperties properties;
  // Get subjets
  reco::Jet::Constituents subjets = ihardJet.getJetConstituents();
  properties.nSubJets = subjets.size();  // number of subjets
  properties.topMass = ihardJet.mass();  // jet mass
  properties.minMass = 999999.;          // minimum mass pairing

  // Require at least three subjets in all cases, if not, untagged
  if (properties.nSubJets >= 3) {
    // Take the highest 3 pt subjets for cuts
    sort(subjets.begin(), subjets.end(), GreaterByPtCandPtrUser());

    // Now look at the subjets that were formed
    for (int isub = 0; isub < 2; ++isub) {
      // Get this subjet
      const reco::Jet::Constituent& icandJet = subjets[isub];

      // Now look at the "other" subjets than this one, form the minimum invariant mass
      // pairing, as well as the "closest" combination to the W mass
      for (int jsub = isub + 1; jsub < 3; ++jsub) {
        // Get the second subjet
        const reco::Jet::Constituent& jcandJet = subjets[jsub];

        reco::Candidate::LorentzVector wCand = icandJet->p4() + jcandJet->p4();

        // Get the candidate mass
        double imw = wCand.mass();

        // Find the minimum mass pairing.
        if (fabs(imw) < properties.minMass) {
          properties.minMass = imw;
        }
      }  // end second loop over subjets
    }  // end first loop over subjets
  }  // endif 3 subjets

  if (properties.minMass == 999999)
    properties.minMass = -1;

  return properties;
}

// -*- C++ -*-
//
// Package:    HLTCATopTagFilter
// Class:      HLTCATopTagFilter
//
/**\class HLTCATopTagFilter HLTCATopTagFilter.cc UserCode/HLTCATopTagFilter/plugins/HLTCATopTagFilter.cc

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

HLTCATopTagFilter::HLTCATopTagFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      src_(iConfig.getParameter<edm::InputTag>("src")),
      pfsrc_(iConfig.getParameter<edm::InputTag>("pfsrc")),
      inputToken_(consumes<reco::BasicJetCollection>(src_)),
      inputPFToken_(consumes<reco::PFJetCollection>(pfsrc_)) {
  TopMass_ = iConfig.getParameter<double>("TopMass");
  minTopMass_ = iConfig.getParameter<double>("minTopMass");
  maxTopMass_ = iConfig.getParameter<double>("maxTopMass");
  minMinMass_ = iConfig.getParameter<double>("minMinMass");
}

HLTCATopTagFilter::~HLTCATopTagFilter() = default;

void HLTCATopTagFilter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<double>("TopMass", 171.);
  desc.add<double>("maxTopMass", 230.);
  desc.add<double>("minTopMass", 140.);
  desc.add<double>("minMinMass", 50.);
  desc.add<edm::InputTag>("src", edm::InputTag("hltParticleFlow"));
  desc.add<edm::InputTag>("pfsrc", edm::InputTag("selectedPFJets"));
  desc.add<int>("triggerType", trigger::TriggerJet);
  descriptions.add("hltCA8TopTagFilter", desc);
}
// ------------ method called to for each event  ------------

bool HLTCATopTagFilter::hltFilter(edm::Event& iEvent,
                                  const edm::EventSetup& iSetup,
                                  trigger::TriggerFilterObjectWithRefs& filterobject) const {
  //get basic jets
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
  CATopJetHelperUser helper(TopMass_);
  CATopJetProperties properties;

  // Now loop over the hard jets and do kinematic cuts
  auto ihardJet = pBasicJets->begin(), ihardJetEnd = pBasicJets->end();
  auto ipfJet = pfJets->begin();
  bool pass = false;

  for (; ihardJet != ihardJetEnd; ++ihardJet, ++ipfJet) {
    //if (ihardJet->pt() < 350) continue;

    // Get properties
    properties = helper((reco::Jet&)*ihardJet);

    if (properties.nSubJets < 3 || properties.minMass < minMinMass_ || properties.topMass < minTopMass_ ||
        properties.topMass > maxTopMass_)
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
// ------------ method called once each job just before starting event loop  ------------

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTCATopTagFilter);
