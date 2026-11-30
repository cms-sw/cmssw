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
      nOrs_(mhtLabels_.size()),  // number of settings to .OR.
      useHt_(!htLabels_.empty()) {
  // The MHT settings must be non-empty and have the same length.
  // The HT settings are either all empty (MHT only) or have that same length.
  size_t const nHt = useHt_ ? nOrs_ : 0;
  if (nOrs_ == 0 || minMht_.size() != nOrs_ || htLabels_.size() != nHt || minHt_.size() != nHt ||
      minMeff_.size() != nHt || meffSlope_.size() != nHt) {
    throw edm::Exception(edm::errors::Configuration)
        << "HLTHtMhtFilter: inconsistent module configuration. mhtLabels and minMht must be non-empty and have the "
           "same size. htLabels, minHt, minMeff and meffSlope must either all be empty (no HT requirement), or have "
           "that same size. Sizes found: mhtLabels="
        << mhtLabels_.size() << ", minMht=" << minMht_.size() << ", htLabels=" << htLabels_.size()
        << ", minHt=" << minHt_.size() << ", minMeff=" << minMeff_.size() << ", meffSlope=" << meffSlope_.size() << ".";
  }

  for (unsigned int i = 0; i < nOrs_; ++i) {
    if (useHt_)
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
  // Element i of each vector defines the i-th set of requirements.
  // The filter accepts the event if at least one set is satisfied.
  // mhtLabels and minMht must be non-empty and have the same size.
  // htLabels, minHt, minMeff and meffSlope are optional: leave them all empty to only cut on MHT,
  // otherwise they must have the same size as mhtLabels.
  desc.add<std::vector<edm::InputTag> >("mhtLabels", {edm::InputTag("hltHtMhtProducer")})
      ->setComment("Collections providing MHT (stored as pt of the first element).");
  desc.add<std::vector<double> >("minMht", {70.})
      ->setComment("Strict lower cut on MHT. Use a negative value to disable it.");
  desc.add<std::vector<edm::InputTag> >("htLabels", std::vector<edm::InputTag>())
      ->setComment("Optional. Collections providing HT (stored as sumEt of the first element).");
  desc.add<std::vector<double> >("minHt", std::vector<double>())
      ->setComment("Optional, requires htLabels. Strict lower cut on HT. Use a negative value to disable it.");
  desc.add<std::vector<double> >("minMeff", std::vector<double>())
      ->setComment(
          "Optional, requires htLabels. Strict lower cut on sqrt(MHT + meffSlope * HT). Use a negative value to "
          "disable it.");
  desc.add<std::vector<double> >("meffSlope", std::vector<double>())
      ->setComment("Optional, requires htLabels. Weight of HT in the variable sqrt(MHT + meffSlope * HT).");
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
      if (useHt_)
        filterproduct.addCollectionTag(htLabels_[i]);
      filterproduct.addCollectionTag(mhtLabels_[i]);
    }

    edm::Handle<reco::METCollection> hht;
    double ht = 0;
    if (useHt_) {
      iEvent.getByToken(m_theHtToken[i], hht);
      if (!hht->empty())
        ht = hht->front().sumEt();
    }

    edm::Handle<reco::METCollection> hmht;
    iEvent.getByToken(m_theMhtToken[i], hmht);
    double mht = 0;
    if (!hmht->empty())
      mht = hmht->front().pt();

    // Check if the event passes this cut set
    bool const passMht = mht > minMht_[i];
    bool const passHt = !useHt_ || (ht > minHt_[i] && sqrt(mht + meffSlope_[i] * ht) > minMeff_[i]);
    accept = accept || (passMht && passHt);
    // In principle we could break if accepted, but in order to save
    // for offline analysis all possible decisions we keep looping here
    // in term of timing this will not matter much; typically 1 or 2 cut-sets
    // will be checked only

    // Store the object that was cut on and the ref to it
    // (even if it is not accepted)
    if (useHt_) {
      edm::Ref<reco::METCollection> htref(hht, 0);
      filterproduct.addObject(trigger::TriggerTHT, htref);  // save as TriggerTHT object
    }
    edm::Ref<reco::METCollection> mhtref(hmht, 0);
    filterproduct.addObject(trigger::TriggerMHT, mhtref);  // save as TriggerMHT object
  }

  return accept;
}
