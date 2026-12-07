#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/CaloJetCollection.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/JetReco/interface/PFJetCollection.h"

#include "HLTJetHFCleaner.h"
#include "HLTJetsMatchedToFilteredJetsProducer.h"

typedef HLTJetsMatchedToFilteredJetsProducer<reco::CaloJet, reco::CaloJetRef>
    HLTCaloJetsMatchedToFilteredCaloJetsProducer;
DEFINE_FWK_MODULE(HLTCaloJetsMatchedToFilteredCaloJetsProducer);

typedef HLTJetsMatchedToFilteredJetsProducer<reco::CaloJet, reco::PFJetRef> HLTCaloJetsMatchedToFilteredPFJetsProducer;
DEFINE_FWK_MODULE(HLTCaloJetsMatchedToFilteredPFJetsProducer);

typedef HLTJetsMatchedToFilteredJetsProducer<reco::PFJet, reco::CaloJetRef> HLTPFJetsMatchedToFilteredCaloJetsProducer;
DEFINE_FWK_MODULE(HLTPFJetsMatchedToFilteredCaloJetsProducer);

typedef HLTJetsMatchedToFilteredJetsProducer<reco::PFJet, reco::PFJetRef> HLTPFJetsMatchedToFilteredPFJetsProducer;
DEFINE_FWK_MODULE(HLTPFJetsMatchedToFilteredPFJetsProducer);

typedef HLTJetHFCleaner<reco::CaloJet> HLTCaloJetHFCleaner;
DEFINE_FWK_MODULE(HLTCaloJetHFCleaner);

typedef HLTJetHFCleaner<reco::PFJet> HLTPFJetHFCleaner;
DEFINE_FWK_MODULE(HLTPFJetHFCleaner);
