import FWCore.ParameterSet.Config as cms

from RecoLocalFastTime.FTLRecProducers.etlRecHitSoAToAoSProducer_cfi import etlRecHitSoAToAoSProducer

etlRecHitsAoS = etlRecHitSoAToAoSProducer.clone(
    etlRecHitsSoATag = cms.InputTag("etlRecHitsSoA"),
    etlRecHitsAoSTag = cms.string("etlRecHits")
)
