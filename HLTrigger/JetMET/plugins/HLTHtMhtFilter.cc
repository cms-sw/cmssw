#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/METReco/interface/METFwd.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include "FWCore/Framework/interface/MakerMacros.h"

/** \class HLTHtMhtFilter
 *
 *  \brief  This filters events based on HT and MHT produced by HLTHtMhtProducer
 *  \author Steven Lowette
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  This filter can accept more than one pair of HT and MHT. An event is kept
 *  if at least one pair satisfies:
 *    - HT > `minHt_[i]` ; and
 *    - MHT > `minMht_[i]`
 *
 *  The HT is optional: if `htLabels` is empty, only the MHT requirement
 *  (MHT > `minMht_[i]`) is applied, no HT object is stored in the output,
 *  and `minHt`, `minMeff` and `meffSlope` must also be empty.
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

// Class declaration
class HLTHtMhtFilter : public HLTFilter {
public:
  explicit HLTHtMhtFilter(const edm::ParameterSet& iConfig);
  ~HLTHtMhtFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event& iEvent,
                 const edm::EventSetup& iSetup,
                 trigger::TriggerFilterObjectWithRefs& filterproduct) const override;

private:
  /// Minimum HT requirements
  std::vector<double> minHt_;

  /// Minimum MHT requirements
  std::vector<double> minMht_;

  /// Input reco::MET collections to retrieve HT and MHT
  std::vector<edm::InputTag> htLabels_;
  std::vector<edm::InputTag> mhtLabels_;

  /// number of sets of requirements, one of which must be satisfied
  const unsigned int nOrs_;

  /// whether HT is used, i.e. htLabels is not empty
  const bool useHt_;

  std::vector<edm::EDGetTokenT<reco::METCollection> > m_theHtToken;
  std::vector<edm::EDGetTokenT<reco::METCollection> > m_theMhtToken;
};

/** \class HLTHtMhtFilter
 *
 * See header file for documentation
 *
 *  \author Steven Lowette
 *
 */

// Constructor
HLTHtMhtFilter::HLTHtMhtFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      minHt_(iConfig.getParameter<std::vector<double> >("minHt")),
      minMht_(iConfig.getParameter<std::vector<double> >("minMht")),
      htLabels_(iConfig.getParameter<std::vector<edm::InputTag> >("htLabels")),
      mhtLabels_(iConfig.getParameter<std::vector<edm::InputTag> >("mhtLabels")),
      nOrs_(mhtLabels_.size()),  // number of settings to .OR.
      useHt_(!htLabels_.empty()) {
  // The MHT settings must be non-empty and have the same length.
  // The HT settings are either all empty (MHT only) or have that same length.
  size_t const nHt = useHt_ ? nOrs_ : 0;
  if (nOrs_ == 0 || minMht_.size() != nOrs_ || htLabels_.size() != nHt || minHt_.size() != nHt) {
    throw edm::Exception(edm::errors::Configuration)
        << "HLTHtMhtFilter: inconsistent module configuration. mhtLabels and minMht must be non-empty and have the "
           "same size. htLabels and minHt must either all be empty (no HT requirement), or have "
           "that same size. Sizes found: mhtLabels="
        << mhtLabels_.size() << ", minMht=" << minMht_.size() << ", htLabels=" << htLabels_.size()
        << ", minHt=" << minHt_.size() << ".";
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
  // htLabels and minHt are optional: leave them all empty to only cut on MHT,
  // otherwise they must have the same size as mhtLabels.
  desc.add<std::vector<edm::InputTag> >("mhtLabels", {edm::InputTag("hltHtMhtProducer")})
      ->setComment("Collections providing MHT (stored as pt of the first element).");
  desc.add<std::vector<double> >("minMht", {70.})
      ->setComment("Strict lower cut on MHT. Use a negative value to disable it.");
  desc.add<std::vector<edm::InputTag> >("htLabels", std::vector<edm::InputTag>())
      ->setComment("Optional. Collections providing HT (stored as sumEt of the first element).");
  desc.add<std::vector<double> >("minHt", std::vector<double>())
      ->setComment("Optional, requires htLabels. Strict lower cut on HT. Use a negative value to disable it.");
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
    bool const passHt = !useHt_ || ht > minHt_[i];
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

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTHtMhtFilter);
