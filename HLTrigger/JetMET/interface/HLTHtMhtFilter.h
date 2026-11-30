#ifndef HLTHtMhtFilter_h_
#define HLTHtMhtFilter_h_

/** \class HLTHtMhtFilter
 *
 *  \brief  This filters events based on HT and MHT produced by HLTHtMhtProducer
 *  \author Steven Lowette
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  This filter can accept more than one pair of HT and MHT. An event is kept
 *  if at least one pair satisfies:
 *    - HT > `minHt_[i]` ; and
 *    - MHT > `minMht_[i]` ; and
 *    - sqrt(MHT + `meffSlope_[i]` * HT) > `minMeff_[i]`
 *
 *  The HT is optional: if `htLabels` is empty, only the MHT requirement
 *  (MHT > `minMht_[i]`) is applied, no HT object is stored in the output,
 *  and `minHt`, `minMeff` and `meffSlope` must also be empty.
 *
 */

#include "HLTrigger/HLTcore/interface/HLTFilter.h"

#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/METReco/interface/METFwd.h"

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

  /// Minimum Meff requirements
  std::vector<double> minMeff_;

  /// Meff slope requirements
  std::vector<double> meffSlope_;

  /// Input reco::MET collections to retrieve HT (optional) and MHT
  std::vector<edm::InputTag> htLabels_;
  std::vector<edm::InputTag> mhtLabels_;

  /// number of sets of requirements, one of which must be satisfied
  const unsigned int nOrs_;

  /// whether HT is used, i.e. htLabels is not empty
  const bool useHt_;

  std::vector<edm::EDGetTokenT<reco::METCollection> > m_theHtToken;
  std::vector<edm::EDGetTokenT<reco::METCollection> > m_theMhtToken;
};

#endif  // HLTHtMhtFilter_h_
