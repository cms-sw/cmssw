import FWCore.ParameterSet.Config as cms

hltHgcalSoALayerClustersProducerMuonSeeded = cms.EDProducer("HGCalSoALayerClustersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsLayerClustersSoA = cms.InputTag("hltHgcalSoARecHitsLayerClustersProducerMuonSeeded"),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerMuonSeeded"),
    detector = cms.string('EE'),
    positionDeltaRho2 = cms.float(1.69),
    thresholdW0 = cms.float(2.9),
    nHitsTime = cms.uint32(3)
)
