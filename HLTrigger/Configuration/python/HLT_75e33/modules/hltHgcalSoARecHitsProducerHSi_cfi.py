import FWCore.ParameterSet.Config as cms
from ..psets.HGCAL_reco_constants_cfi import HGCAL_reco_constants as HGCAL_reco_constants
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

hltHgcalSoARecHitsProducerHSi = cms.EDProducer("HGCalSoARecHitsProducer@alpaka",
    ticlGeom = cms.ESInputTag('', 'hlt'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    dEdXweights = cms.vfloat(HGCAL_reco_constants.dEdXweights.value()),
    detector = cms.string('FH'),
    ecut = cms.float(3),
    fcPerEle = cms.float(HGCAL_reco_constants.fcPerEle.value()),
    fcPerMip = cms.vfloat(HGCAL_reco_constants.fcPerMip.value()),
    maxNumberOfThickIndices = HGCAL_reco_constants.maxNumberOfThickIndices,
    noises = cms.vfloat(HGCAL_reco_constants.noises.value()),
    recHits = cms.InputTag("hltHGCalRecHit","HGCHEFRecHits"),
    thicknessCorrection = cms.vfloat(HGCAL_reco_constants.thicknessCorrection.value()),
)

hltHgcalSoARecHitsProducerHSiSerialSync = makeSerialClone(hltHgcalSoARecHitsProducerHSi)
