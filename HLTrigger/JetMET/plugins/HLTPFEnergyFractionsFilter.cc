#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/JetReco/interface/PFJetCollection.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Framework/interface/MakerMacros.h"

/** \class HLTPFEnergyFractionsFilter
 *
 *  \author Srimanobhas Phat
 *
 *  This filter is used to filter the PFJet collection using JetID.
 *  If you want to work with general PFJet collection, please use PFJetIDProducer instead.
 *
 *  This filter will reject event in 2 cases, 
 *   (1) No. of jets < NJet_ threshold. The default is 1 (You really need to be careful this setting).
 *   (2) One or more first NJet_ jets has PFEFs out of thresholds.
 *
 *  Just to warn you that, analyzers need to understand well their signals and percentage of loss if you apply this cut.
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

//
// class declaration
//

class HLTPFEnergyFractionsFilter : public HLTFilter {
public:
  explicit HLTPFEnergyFractionsFilter(const edm::ParameterSet&);
  ~HLTPFEnergyFractionsFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event&,
                 const edm::EventSetup&,
                 trigger::TriggerFilterObjectWithRefs& filterproduct) const override;

private:
  edm::EDGetTokenT<reco::PFJetCollection> m_thePFJetToken;
  edm::InputTag inputPFJetTag_;  // input tag identifying pfjets
  unsigned int nJet_;            // No. of jet to check with this filter
  double min_CEEF_;
  double max_CEEF_;
  double min_NEEF_;
  double max_NEEF_;
  double min_CHEF_;
  double max_CHEF_;
  double min_NHEF_;
  double max_NHEF_;
  int triggerType_;
};

/** \class HLTPFEnergyFractionsFilter
*
*
*  \author Srimanobhas Phat
*
*  Please see the description of this class in
*  "HLTrigger/JetMET/plugins/HLTPFEnergyFractionsFilter.cc"
*
*/

//
// constructors and destructor
//
HLTPFEnergyFractionsFilter::HLTPFEnergyFractionsFilter(const edm::ParameterSet& iConfig) : HLTFilter(iConfig) {
  inputPFJetTag_ = iConfig.getParameter<edm::InputTag>("inputPFJetTag");
  nJet_ = iConfig.getParameter<unsigned int>("nJet");
  min_CEEF_ = iConfig.getParameter<double>("min_CEEF");
  max_CEEF_ = iConfig.getParameter<double>("max_CEEF");
  min_NEEF_ = iConfig.getParameter<double>("min_NEEF");
  max_NEEF_ = iConfig.getParameter<double>("max_NEEF");
  min_CHEF_ = iConfig.getParameter<double>("min_CHEF");
  max_CHEF_ = iConfig.getParameter<double>("max_CHEF");
  min_NHEF_ = iConfig.getParameter<double>("min_NHEF");
  max_NHEF_ = iConfig.getParameter<double>("max_NHEF");
  triggerType_ = iConfig.getParameter<int>("triggerType");
  m_thePFJetToken = consumes<reco::PFJetCollection>(inputPFJetTag_);
}

HLTPFEnergyFractionsFilter::~HLTPFEnergyFractionsFilter() = default;

void HLTPFEnergyFractionsFilter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<edm::InputTag>("inputPFJetTag", edm::InputTag("hltAntiKT5PFJets"));
  desc.add<unsigned int>("nJet", 1);
  desc.add<double>("min_CEEF", -99.);
  desc.add<double>("max_CEEF", 99.);
  desc.add<double>("min_NEEF", -99.);
  desc.add<double>("max_NEEF", 99.);
  desc.add<double>("min_CHEF", -99.);
  desc.add<double>("max_CHEF", 99.);
  desc.add<double>("min_NHEF", -99.);
  desc.add<double>("max_NHEF", 99.);
  desc.add<int>("triggerType", trigger::TriggerJet);
  descriptions.add("hltPFEnergyFractionsFilter", desc);
}

// ------------ method called to produce the data  ------------
bool HLTPFEnergyFractionsFilter::hltFilter(edm::Event& iEvent,
                                           const edm::EventSetup& iSetup,
                                           trigger::TriggerFilterObjectWithRefs& filterproduct) const {
  using namespace std;
  using namespace edm;
  using namespace reco;
  using namespace trigger;

  // The filter object
  if (saveTags())
    filterproduct.addCollectionTag(inputPFJetTag_);

  // PFJets
  edm::Handle<PFJetCollection> recopfjets;
  iEvent.getByToken(m_thePFJetToken, recopfjets);

  //Checking
  bool accept(false);

  if (recopfjets->size() >= nJet_) {
    accept = true;
    unsigned int countJet(0);
    //PF information
    auto i(recopfjets->begin());
    for (; i != recopfjets->end(); ++i) {
      if (countJet >= nJet_)
        break;
      //
      if (i->chargedEmEnergyFraction() < min_CEEF_)
        accept = false;
      if (i->chargedEmEnergyFraction() > max_CEEF_)
        accept = false;
      //
      if (i->neutralEmEnergyFraction() < min_NEEF_)
        accept = false;
      if (i->neutralEmEnergyFraction() > max_NEEF_)
        accept = false;
      //
      if (i->chargedHadronEnergyFraction() < min_CHEF_)
        accept = false;
      if (i->chargedHadronEnergyFraction() > max_CHEF_)
        accept = false;
      //
      if (i->neutralHadronEnergyFraction() < min_NHEF_)
        accept = false;
      if (i->neutralHadronEnergyFraction() > max_NHEF_)
        accept = false;
      //
      if (accept == false)
        break;
      countJet++;
    }

    //Store NJet_ jets
    if (accept == true) {
      countJet = 0;
      auto i(recopfjets->begin());
      for (; i != recopfjets->end(); ++i) {
        if (countJet >= nJet_)
          break;
        filterproduct.addObject(triggerType_, PFJetRef(recopfjets, distance(recopfjets->begin(), i)));
        countJet++;
      }
    }
  }  // End of (recopfjets->size() >= nJet_)

  return accept;
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTPFEnergyFractionsFilter);
