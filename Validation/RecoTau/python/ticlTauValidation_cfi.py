import FWCore.ParameterSet.Config as cms

ticlGenVisTaus = cms.EDProducer(
    "GenVisTauProducer",
    src=cms.InputTag("tauGenJetsSelectorAllHadrons"),
    srcGenParticles=cms.InputTag("genParticles"),
)

