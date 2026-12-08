import FWCore.ParameterSet.Config as cms

hltHgcalSoARecHitsLayerClustersProducerHSciMuonSeeded = cms.EDProducer("HGCalCLUEsteringLayerClustersProducer@alpaka",
    ticlGeom = cms.ESInputTag('', 'hlt'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerHSciMuonSeeded"),
    detector = cms.string('BH'),
    deltac = cms.float(0.0315),
    kappa = cms.float(9),
    outlierDeltaFactor = cms.float(2.0),
    extremesFromGeometry = cms.bool(False)
)
