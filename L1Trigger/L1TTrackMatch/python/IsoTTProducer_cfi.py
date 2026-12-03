import FWCore.ParameterSet.Config as cms

IsoTTEmulation = cms.EDProducer('IsoTTProducer',
    L1TrackInputTag = cms.InputTag("l1tTrackVertexNNAssociationProducer", "Level1TTTracksSelectedAssociated"),
    L1PVertexInputTag = cms.InputTag("l1tVertexFinderEmulator", "L1VerticesEmulation"),
    minPt = cms.double(2.5),
    maxEta = cms.double(2.5),
    minTQMVAScore = cms.double(5),
    minVtxAssoc = cms.double(6),
    deltaR = cms.double(0.1),
    useDZCut = cms.bool(False),
    dzCut = cms.double(0.3)
)
