import FWCore.ParameterSet.Config as cms

from RecoLocalFastTime.FTLRecProducers.btlRecHitSoAToAoSProducer_cfi import btlRecHitSoAToAoSProducer

btlRecHitsAoS = btlRecHitSoAToAoSProducer.clone(
    btlRecHitsSoATag = cms.InputTag("btlRecHitsSoA"),
    btlRecHitsAoSTag = cms.string("btlRecHits")
)
