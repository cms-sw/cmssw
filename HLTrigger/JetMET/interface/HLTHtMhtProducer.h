#ifndef HLTHtMhtProducer_h_
#define HLTHtMhtProducer_h_

/** \class HLTHtMhtProducer
 *
 *  \author Steven Lowette
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  This produces a reco::MET object that stores HT and MHT
 *
 *  - MHT: magnitude of the negative vector sum of all jets' pT in an event,
 *    subject to kinematic selections.
 *    - It is the vector counterpart of HT, the scalar sum of the same jets' pT.
 *    - MHT measures how unbalanced the hadronic activity is in the transverse plane.
 *    - HT measures how much hadronic activity is present.
 *
 *  MHT can include or exclude the contribution from muons.
 *  HT is stored as `sumet_`, MHT is stored as `p4_` in the output.
 *
 */

#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "DataFormats/Common/interface/View.h"
#include "DataFormats/Candidate/interface/CandidateFwd.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"

namespace edm {
  class ConfigurationDescriptions;
}

// Class declaration
class HLTHtMhtProducer : public edm::stream::EDProducer<> {
public:
  explicit HLTHtMhtProducer(const edm::ParameterSet& iConfig);
  ~HLTHtMhtProducer() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  void produce(edm::Event& iEvent, const edm::EventSetup& iSetup) override;

private:
  /// Use pt; otherwise, use et.
  bool usePt_;

  /// Exclude PF muons in the MHT calculation (but not HT)
  /// Ignored if pfCandidatesLabel_ is empty.
  bool excludePFMuons_;

  /// Minimum number of jets passing pt and eta requirements
  int minNJetHt_;
  int minNJetMht_;

  /// Minimum pt requirement for jets
  double minPtJetHt_;
  double minPtJetMht_;

  /// Maximum (abs) eta requirement for jets
  double maxEtaJetHt_;
  double maxEtaJetMht_;

  /// Input jet (or any other reco::Candidate-based collection, e.g. CaloTowers) and PFCandidate collections
  edm::InputTag jetsLabel_;
  edm::InputTag pfCandidatesLabel_;

  edm::EDGetTokenT<reco::CandidateView> m_theJetToken;
  edm::EDGetTokenT<reco::PFCandidateCollection> m_thePFCandidateToken;
};

#endif  // HLTHtMhtProducer_h_
