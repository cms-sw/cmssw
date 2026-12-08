import FWCore.ParameterSet.Config as cms

hltHgcalSoARecHitsLayerClustersProducerMuonSeeded = cms.EDProducer("HGCalCLUEsteringLayerClustersProducer@alpaka",
    ticlGeom = cms.ESInputTag('', 'hlt'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalRecHitsSoA = cms.InputTag("hltHgcalSoARecHitsProducerMuonSeeded"),
    detector = cms.string('EE'),
    deltac = cms.float(1.3),
    kappa = cms.float(9),
    outlierDeltaFactor = cms.float(2.0),
    extremesFromGeometry = cms.bool(False)
)
