import FWCore.ParameterSet.Config as cms

hltBarrelRecHitsSoAEBMuonSeeded = cms.EDProducer("ECALRecHitSoAProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    src = cms.InputTag("hltEcalRecHitMuonSeeded","EcalRecHitsEB"),
    synchronise = cms.untracked.bool(False)
)
