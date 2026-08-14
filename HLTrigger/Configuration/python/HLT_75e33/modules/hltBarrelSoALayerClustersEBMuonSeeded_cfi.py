import FWCore.ParameterSet.Config as cms

hltBarrelSoALayerClustersEBMuonSeeded = cms.EDProducer("BarrelSoALayerClustersProducerECAL@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    recHits = cms.InputTag("hltBarrelPFRecHitsSoAEBMuonSeeded"),
    barrelRecHitsLayerClustersSoA = cms.InputTag("hltBarrelCLUEsteringEBMuonSeeded")
)
