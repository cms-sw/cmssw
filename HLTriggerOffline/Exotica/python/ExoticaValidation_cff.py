### This file defines the ExoticaValidationSequence, to be put
### together with the other sequences in
### HLTriggerOffline/Common/python/HLTValidation_cff.py
### Also defines some Producers.

import FWCore.ParameterSet.Config as cms

from HLTriggerOffline.Exotica.hltExoticaValidator_cfi import *

# We create a basic HT variable here
recoExoticaValidationHT = cms.EDProducer(
    "PFMETProducer",
    src = cms.InputTag("ak4PFJetsCHS"),
    alias = cms.string('PFMHT'),
    globalThreshold = cms.double(30.0),
    calculateSignificance = cms.bool(False),
    srcJets = cms.InputTag("ak4PFJetsCHS") # for significance calculation
    )

recoExoticaValidationCaloHT = cms.EDProducer(
    "CaloMETProducer",
    src = cms.InputTag("ak4CaloJets"),
    noHF = cms.bool( True ),
    alias = cms.string('CaloMHT'),
    globalThreshold = cms.double(30.0),
    calculateSignificance = cms.bool( False ),
    )

ExoticaValidationProdSeq = cms.Sequence(
    recoExoticaValidationHT + recoExoticaValidationCaloHT
    )

ExoticaValidationSequence = cms.Sequence(
    hltExoticaValidator
    )

#HLTExoticaVal_FastSim = cms.Sequence(
#    recoExoticaValidationHLTFastSim_seq +
#    hltExoticaValidator
#    )
