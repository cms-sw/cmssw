#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/JetReco/interface/Jet.h"
#include "DataFormats/JetReco/interface/JetCollection.h"
#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/METReco/interface/METFwd.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/ParticleFlowReco/interface/PFRecTrack.h"
#include "DataFormats/ParticleFlowReco/interface/PFRecTrackFwd.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

#include <cmath>
#include <memory>

/** \class HLTTrackMETProducer
 *
 *  \brief  This produces a reco::MET object that stores MHT (or MET)
 *  \author Steven Lowette
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  MHT (or MET) is calculated using one of the input collections:
 *    - Calo or PF jets
 *    - tracks
 *    - PF tracks
 *    - PF charged candidates
 *    - PF candidates
 *  MHT can include or exclude the contribution from PF muons (excludePFMuons):
 *    - jets: the muons that are constituents of the jets passing the selection are added back
 *      (requires jets with PF candidates as daughters, e.g. PFJets)
 *    - PF (charged) candidates: the muons are not subtracted
 *    - tracks, PF tracks: not supported
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

// Class declaration
class HLTTrackMETProducer : public edm::stream::EDProducer<> {
public:
  explicit HLTTrackMETProducer(const edm::ParameterSet& iConfig);
  ~HLTTrackMETProducer() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  void produce(edm::Event& iEvent, const edm::EventSetup& iSetup) override;

private:
  /// Use pt; otherwise, use et.
  /// Ignored if jets are not used as input.
  bool usePt_;

  /// Use reco tracks as input instead of jets.
  /// If true, it overrides usePFRecTracks, usePFCandidatesCharged_ & usePFCandidates_.
  bool useTracks_;

  /// Use PF tracks as input instead of jets.
  /// If true, it overrides usePFCandidatesCharged_ & usePFCandidates_.
  bool usePFRecTracks_;

  /// Use PF charged candidates as input instead of jets.
  /// If true, it overrides usePFCandidates_.
  bool usePFCandidatesCharged_;

  /// Use PF candidates as input instead of jets.
  bool usePFCandidates_;

  /// Exclude PF muons in the MHT calculation (but not HT)
  /// Not supported if tracks or PF tracks are used as input.
  bool excludePFMuons_;

  /// Minimum number of jets passing pt and eta requirements
  /// Ignored if jets are not used as input
  int minNJet_;

  /// Minimum pt requirement for jets (or objects used as input)
  double minPtJet_;

  /// Maximum (abs) eta requirement for jets (or objects used as input)
  double maxEtaJet_;

  /// Input jet, track, PFRecTrack, PFCandidate collections
  edm::InputTag jetsLabel_;
  edm::InputTag tracksLabel_;
  edm::InputTag pfRecTracksLabel_;
  edm::InputTag pfCandidatesLabel_;

  edm::EDGetTokenT<reco::JetView> m_theJetToken;
  edm::EDGetTokenT<reco::TrackCollection> m_theTrackToken;
  edm::EDGetTokenT<reco::PFRecTrackCollection> m_theRecTrackToken;
  edm::EDGetTokenT<reco::PFCandidateCollection> m_thePFCandidateToken;
};

// Constructor
HLTTrackMETProducer::HLTTrackMETProducer(const edm::ParameterSet& iConfig)
    : usePt_(iConfig.getParameter<bool>("usePt")),
      useTracks_(iConfig.getParameter<bool>("useTracks")),
      usePFRecTracks_(iConfig.getParameter<bool>("usePFRecTracks")),
      usePFCandidatesCharged_(iConfig.getParameter<bool>("usePFCandidatesCharged")),
      usePFCandidates_(iConfig.getParameter<bool>("usePFCandidates")),
      excludePFMuons_(iConfig.getParameter<bool>("excludePFMuons")),
      minNJet_(iConfig.getParameter<int>("minNJet")),
      minPtJet_(iConfig.getParameter<double>("minPtJet")),
      maxEtaJet_(iConfig.getParameter<double>("maxEtaJet")),
      jetsLabel_(iConfig.getParameter<edm::InputTag>("jetsLabel")),
      tracksLabel_(iConfig.getParameter<edm::InputTag>("tracksLabel")),
      pfRecTracksLabel_(iConfig.getParameter<edm::InputTag>("pfRecTracksLabel")),
      pfCandidatesLabel_(iConfig.getParameter<edm::InputTag>("pfCandidatesLabel")) {
  m_theJetToken = consumes<edm::View<reco::Jet>>(jetsLabel_);
  m_theTrackToken = consumes<reco::TrackCollection>(tracksLabel_);
  m_theRecTrackToken = consumes<reco::PFRecTrackCollection>(pfRecTracksLabel_);
  m_thePFCandidateToken = consumes<reco::PFCandidateCollection>(pfCandidatesLabel_);

  // Each input collection overrides the following ones (see the header)
  if (useTracks_)
    usePFRecTracks_ = usePFCandidatesCharged_ = usePFCandidates_ = false;
  else if (usePFRecTracks_)
    usePFCandidatesCharged_ = usePFCandidates_ = false;
  else if (usePFCandidatesCharged_)
    usePFCandidates_ = false;

  if (excludePFMuons_ && (useTracks_ || usePFRecTracks_))
    throw cms::Exception("Configuration")
        << "HLTTrackMETProducer: excludePFMuons is not supported with tracks or PF tracks as input.";

  if ((usePFCandidatesCharged_ || usePFCandidates_) && pfCandidatesLabel_.label().empty())
    throw cms::Exception("Configuration")
        << "HLTTrackMETProducer: PF (charged) candidates as input require a non-empty pfCandidatesLabel.";

  // Register the products
  produces<reco::METCollection>();
}

// Destructor
HLTTrackMETProducer::~HLTTrackMETProducer() = default;

// Fill descriptions
void HLTTrackMETProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  // Current default is for hltPFMET
  edm::ParameterSetDescription desc;
  desc.add<bool>("usePt", true);
  desc.add<bool>("useTracks", false);
  desc.add<bool>("usePFRecTracks", false);
  desc.add<bool>("usePFCandidatesCharged", true);
  desc.add<bool>("usePFCandidates", false);
  desc.add<bool>("excludePFMuons", false);
  desc.add<int>("minNJet", 0);
  desc.add<double>("minPtJet", 0.);
  desc.add<double>("maxEtaJet", 999.);
  desc.add<edm::InputTag>("jetsLabel", edm::InputTag("hltAntiKT4PFJets"));
  desc.add<edm::InputTag>("tracksLabel", edm::InputTag("hltL3Muons"));
  desc.add<edm::InputTag>("pfRecTracksLabel", edm::InputTag("hltLightPFTracks"));
  desc.add<edm::InputTag>("pfCandidatesLabel", edm::InputTag("hltParticleFlow"));
  descriptions.add("hltTrackMETProducer", desc);
}

// Produce the products
void HLTTrackMETProducer::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  // Create a pointer to the products
  std::unique_ptr<reco::METCollection> result = std::make_unique<reco::METCollection>();

  bool useJets = !useTracks_ && !usePFRecTracks_ && !usePFCandidatesCharged_ && !usePFCandidates_;
  if (!useJets) {
    minNJet_ = 0;
  }

  edm::Handle<reco::JetView> jets;
  if (useJets)
    iEvent.getByToken(m_theJetToken, jets);

  edm::Handle<reco::TrackCollection> tracks;
  if (useTracks_)
    iEvent.getByToken(m_theTrackToken, tracks);

  edm::Handle<reco::PFRecTrackCollection> pfRecTracks;
  if (usePFRecTracks_)
    iEvent.getByToken(m_theRecTrackToken, pfRecTracks);

  edm::Handle<reco::PFCandidateCollection> pfCandidates;
  if (usePFCandidatesCharged_ || usePFCandidates_)
    iEvent.getByToken(m_thePFCandidateToken, pfCandidates);

  int nj = 0;
  double sumet = 0., mhx = 0., mhy = 0.;

  if (useJets && !jets->empty()) {
    for (reco::JetView::const_iterator j = jets->begin(); j != jets->end(); ++j) {
      double pt = usePt_ ? j->pt() : j->et();
      double eta = j->eta();
      double phi = j->phi();
      double px = usePt_ ? j->px() : j->et() * cos(phi);
      double py = usePt_ ? j->py() : j->et() * sin(phi);

      if (pt > minPtJet_ && std::abs(eta) < maxEtaJet_) {
        mhx -= px;
        mhy -= py;
        sumet += pt;
        ++nj;

        // Add back the muons clustered in this (selected) jet
        if (excludePFMuons_) {
          for (unsigned int i = 0; i < j->numberOfDaughters(); ++i) {
            auto const& constituent = *j->daughter(i);
            if (std::abs(constituent.pdgId()) == 13) {
              mhx += constituent.px();
              mhy += constituent.py();
            }
          }
        }
      }
    }

  } else if (useTracks_ && !tracks->empty()) {
    for (auto const& j : *tracks) {
      double pt = j.pt();
      double px = j.px();
      double py = j.py();
      double eta = j.eta();

      if (pt > minPtJet_ && std::abs(eta) < maxEtaJet_) {
        mhx -= px;
        mhy -= py;
        sumet += pt;
        ++nj;
      }
    }

  } else if (usePFRecTracks_ && !pfRecTracks->empty()) {
    for (auto const& j : *pfRecTracks) {
      double pt = j.trackRef()->pt();
      double px = j.trackRef()->px();
      double py = j.trackRef()->py();
      double eta = j.trackRef()->eta();

      if (pt > minPtJet_ && std::abs(eta) < maxEtaJet_) {
        mhx -= px;
        mhy -= py;
        sumet += pt;
        ++nj;
      }
    }

  } else if ((usePFCandidatesCharged_ || usePFCandidates_) && !pfCandidates->empty()) {
    for (auto const& j : *pfCandidates) {
      if (usePFCandidatesCharged_ && j.charge() == 0)
        continue;
      double pt = j.pt();
      double px = j.px();
      double py = j.py();
      double eta = j.eta();

      if (pt > minPtJet_ && std::abs(eta) < maxEtaJet_) {
        // Muons are not subtracted from the MHT if they are excluded
        if (!excludePFMuons_ || std::abs(j.pdgId()) != 13) {
          mhx -= px;
          mhy -= py;
        }
        sumet += pt;
        ++nj;
      }
    }
  }

  if (nj < minNJet_) {
    sumet = 0;
    mhx = 0;
    mhy = 0;
  }

  reco::MET::LorentzVector p4(mhx, mhy, 0, sqrt(mhx * mhx + mhy * mhy));
  reco::MET::Point vtx(0, 0, 0);
  reco::MET mht(sumet, p4, vtx);
  result->push_back(mht);

  // Put the products into the Event
  iEvent.put(std::move(result));
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTTrackMETProducer);
