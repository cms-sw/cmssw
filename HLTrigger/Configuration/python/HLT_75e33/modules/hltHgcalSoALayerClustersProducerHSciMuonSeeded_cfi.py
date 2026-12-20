import FWCore.ParameterSet.Config as cms

hltHgcalSoALayerClustersProducerHSciMuonSeeded = cms.EDProducer("HGCalSoALayerClustersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsLayerClustersSoA = cms.InputTag("hltHgcalSoARecHitsLayerClustersProducerHSciMuonSeeded"),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerHSciMuonSeeded"),
    detector = cms.string('BH'),
    positionDeltaRho2 = cms.float(1.69),
    thresholdW0 = cms.float(2.9),
    nHitsTime = cms.uint32(3)
)
