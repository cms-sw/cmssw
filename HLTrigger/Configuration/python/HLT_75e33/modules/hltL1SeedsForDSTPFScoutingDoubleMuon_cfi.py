import FWCore.ParameterSet.Config as cms

hltL1SeedsForDSTPFScoutingDoubleMuon = cms.EDFilter(
    "HLTP2GTSingleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    minN = cms.uint32(1),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleTkMu4er2p0_SQ_OS_dR_Max1p6
            name = cms.string('pDoubleTkMuon_4_4_OS_Dr1p2'),
            collection = cms.PSet(
                objectType = cms.string('GMTTkMuons'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        )
    )
)
