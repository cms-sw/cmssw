import FWCore.ParameterSet.Config as cms

from RecoLocalFastTime.FTLRecProducers.btlBaseRecHitSoAToAoSProducer_cfi import btlBaseRecHitSoAToAoSProducer
from RecoLocalFastTime.FTLRecProducers.btlRecHitSoAToAoSProducer_cfi import btlRecHitSoAToAoSProducer

btlBaseRecHitsAoS = btlBaseRecHitSoAToAoSProducer.clone(
    btlBaseRecHitsSoATag = cms.InputTag("btlBaseRecHitsSoA"),
    btlBaseRecHitsAoSTag = cms.string("btlBaseRecHits")
)

btlRecHitsAoS = btlRecHitSoAToAoSProducer.clone(
    btlRecHitsSoATag = cms.InputTag("btlRecHitsSoA"),
    btlRecHitsAoSTag = cms.string("btlRecHits")
)
