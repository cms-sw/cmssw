import FWCore.ParameterSet.Config as cms

hltHgcalSoALayerClustersProducerHSiMuonSeeded = cms.EDProducer("HGCalSoALayerClustersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsLayerClustersSoA = cms.InputTag("hltHgcalSoARecHitsLayerClustersProducerHSiMuonSeeded"),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerHSiMuonSeeded"),
    detector = cms.string('FH'),
    positionDeltaRho2 = cms.float(1.69),
    thresholdW0 = cms.float(2.9),
    nHitsTime = cms.uint32(3)
)
