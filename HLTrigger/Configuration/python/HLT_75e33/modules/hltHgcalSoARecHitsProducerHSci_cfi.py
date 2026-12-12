import FWCore.ParameterSet.Config as cms
from ..psets.HGCAL_reco_constants_cfi import HGCAL_reco_constants as HGCAL_reco_constants
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

hltHgcalSoARecHitsProducerHSci = cms.EDProducer("HGCalSoARecHitsProducer@alpaka",
    ticlGeom = cms.ESInputTag('', 'hlt'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    dEdXweights = cms.vfloat(HGCAL_reco_constants.dEdXweights.value()),
    detector = cms.string('BH'),
    ecut = cms.float(3),
    fcPerEle = cms.float(HGCAL_reco_constants.fcPerEle.value()),
    fcPerMip = cms.vfloat(HGCAL_reco_constants.fcPerMip.value()),
    maxNumberOfThickIndices = HGCAL_reco_constants.maxNumberOfThickIndices,
    noises = cms.vfloat(HGCAL_reco_constants.noises.value()),
    recHits = cms.InputTag("hltHGCalRecHit","HGCHEBRecHits"),
    thicknessCorrection = cms.vfloat(HGCAL_reco_constants.thicknessCorrection.value()),
    noiseMip = HGCAL_reco_constants.noiseMip,
    sciThicknessCorrection = HGCAL_reco_constants.sciThicknessCorrection,
)

hltHgcalSoARecHitsProducerHSciSerialSync = makeSerialClone(hltHgcalSoARecHitsProducerHSci)
