import FWCore.ParameterSet.Config as cms

hltBarrelLayerClustersEBMuonSeeded = cms.EDProducer("BarrelLayerClustersFromSoAProducer",
    src = cms.InputTag("hltBarrelSoALayerClustersEBMuonSeeded"),
    recHits = cms.InputTag("hltBarrelPFRecHitsSoAEBMuonSeeded"),
    barrelRecHitsLayerClustersSoA = cms.InputTag("hltBarrelCLUEsteringEBMuonSeeded"),
    detector = cms.string("EB"),
    nHitsTime = cms.uint32(3),
    timeClname = cms.string("timeLayerCluster"),
    timeResolutionCalc = cms.PSet(
        noiseTerm = cms.double(1.10889),
        constantTerm = cms.double(0.428192),
        corrTermLowE = cms.double(0.0510871),
        threshLowE = cms.double(0.5),
        constantTermLowE = cms.double(0.0),
        noiseTermLowE = cms.double(1.31883),
        threshHighE = cms.double(5.0)
    )
)
