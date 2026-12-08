import FWCore.ParameterSet.Config as cms

hltHgcalSoARecHitsLayerClustersProducerHSiMuonSeeded = cms.EDProducer("HGCalCLUEsteringLayerClustersProducer@alpaka",
    ticlGeom = cms.ESInputTag('', 'hlt'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerHSiMuonSeeded"),
    detector = cms.string('FH'),
    deltac = cms.float(1.3),
    kappa = cms.float(9),
    outlierDeltaFactor = cms.float(2.0),
    extremesFromGeometry = cms.bool(False)
)
