/** \class HLTHtMhtFilter
 *
 * See header file for documentation
 *
 *  \author Steven Lowette
 *
 */

#include "HLTrigger/JetMET/interface/HLTHtMhtFilter.h"

#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"

// Constructor
HLTHtMhtFilter::HLTHtMhtFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      minHt_(iConfig.getParameter<std::vector<double> >("minHt")),
      minMht_(iConfig.getParameter<std::vector<double> >("minMht")),
      minMeff_(iConfig.getParameter<std::vector<double> >("minMeff")),
      meffSlope_(iConfig.getParameter<std::vector<double> >("meffSlope")),
      htLabels_(iConfig.getParameter<std::vector<edm::InputTag> >("htLabels")),
      mhtLabels_(iConfig.getParameter<std::vector<edm::InputTag> >("mhtLabels")),
      nOrs_(htLabels_.size()) {  // number of settings to .OR.
  // All settings must have the same (non-zero) length
  if (nOrs_ == 0 || mhtLabels_.size() != nOrs_ || minHt_.size() != nOrs_ || minMht_.size() != nOrs_ ||
      minMeff_.size() != nOrs_ || meffSlope_.size() != nOrs_) {
    throw edm::Exception(edm::errors::Configuration)
        << "HLTHtMhtFilter: inconsistent module configuration, the parameters htLabels, mhtLabels, minHt, minMht, "
           "minMeff and meffSlope must be non-empty and have the same size. Sizes found: "
        << htLabels_.size() << ", " << mhtLabels_.size() << ", " << minHt_.size() << ", " << minMht_.size() << ", "
        << minMeff_.size() << ", " << meffSlope_.size() << ".";
  }

  for (unsigned int i = 0; i < nOrs_; ++i) {
    m_theHtToken.push_back(consumes<reco::METCollection>(htLabels_[i]));
    m_theMhtToken.push_back(consumes<reco::METCollection>(mhtLabels_[i]));
  }
}

// Destructor
HLTHtMhtFilter::~HLTHtMhtFilter() = default;

// Fill descriptions
void HLTHtMhtFilter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  // All the vectors below must have the same, non-zero, size: element i of each one defines the i-th set of requirements.
  // The filter accepts the event if at least one set is satisfied.
  desc.add<std::vector<edm::InputTag> >("htLabels", {edm::InputTag("hltHtMhtProducer")})
      ->setComment("Collections providing HT (stored as sumEt of the first element).");
  desc.add<std::vector<edm::InputTag> >("mhtLabels", {edm::InputTag("hltHtMhtProducer")})
      ->setComment("Collections providing MHT (stored as pt of the first element).");
  desc.add<std::vector<double> >("minHt", {250.})
      ->setComment("Strict lower cut on HT. Use a negative value to disable it.");
  desc.add<std::vector<double> >("minMht", {70.})
      ->setComment("Strict lower cut on MHT. Use a negative value to disable it.");
  desc.add<std::vector<double> >("minMeff", {0.})
      ->setComment("Strict lower cut on sqrt(MHT + meffSlope * HT). Use a negative value to disable it.");
  desc.add<std::vector<double> >("meffSlope", {1.})
      ->setComment("Weight of HT in the effective mass-like variable sqrt(MHT + meffSlope * HT).");
  descriptions.add("hltHtMhtFilter", desc);
}

// Make filter decision
bool HLTHtMhtFilter::hltFilter(edm::Event& iEvent,
                               const edm::EventSetup& iSetup,
                               trigger::TriggerFilterObjectWithRefs& filterproduct) const {
  bool accept = false;

  // Take the .OR. of all sets of requirements
  for (unsigned int i = 0; i < nOrs_; ++i) {
    // Create the reference to the output filter objects
    if (saveTags()) {
      filterproduct.addCollectionTag(htLabels_[i]);
      filterproduct.addCollectionTag(mhtLabels_[i]);
    }

    edm::Handle<reco::METCollection> hht;
    iEvent.getByToken(m_theHtToken[i], hht);
    double ht = 0;
    if (!hht->empty())
      ht = hht->front().sumEt();

    edm::Handle<reco::METCollection> hmht;
    iEvent.getByToken(m_theMhtToken[i], hmht);
    double mht = 0;
    if (!hmht->empty())
      mht = hmht->front().pt();

    // Check if the event passes this cut set
    accept = accept || (ht > minHt_[i] && mht > minMht_[i] && sqrt(mht + meffSlope_[i] * ht) > minMeff_[i]);
    // In principle we could break if accepted, but in order to save
    // for offline analysis all possible decisions we keep looping here
    // in term of timing this will not matter much; typically 1 or 2 cut-sets
    // will be checked only

    // Store the object that was cut on and the ref to it
    // (even if it is not accepted)
    edm::Ref<reco::METCollection> htref(hht, 0);
    edm::Ref<reco::METCollection> mhtref(hmht, 0);
    filterproduct.addObject(trigger::TriggerTHT, htref);   // save as TriggerTHT object
    filterproduct.addObject(trigger::TriggerMHT, mhtref);  // save as TriggerMHT object
  }

  return accept;
}
