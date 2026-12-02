import FWCore.ParameterSet.Config as cms

from RecoLocalFastTime.FTLRecProducers.etlBaseRecHitSoAToAoSProducer_cfi import etlBaseRecHitSoAToAoSProducer
from RecoLocalFastTime.FTLRecProducers.etlRecHitSoAToAoSProducer_cfi import etlRecHitSoAToAoSProducer

etlBaseRecHitsAoS = etlBaseRecHitSoAToAoSProducer.clone(
    etlBaseRecHitsSoATag = cms.InputTag("etlBaseRecHitsSoA"),
    etlBaseRecHitsAoSTag = cms.string("etlBaseRecHits")
)

etlRecHitsAoS = etlRecHitSoAToAoSProducer.clone(
    etlRecHitsSoATag = cms.InputTag("etlRecHitsSoA"),
    etlRecHitsAoSTag = cms.string("etlRecHits")
)
