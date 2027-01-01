import FWCore.ParameterSet.Config as cms

hltL1SeedsForDSTPFScoutingDoubleEG = cms.EDFilter(
    "HLTP2GTSingleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    minN = cms.uint32(1),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleTkPhoIso
            name = cms.string('pDoubleIsoTkPho22_12'),
            collection = cms.PSet(
                objectType = cms.string('CL2Photons'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleEGEle
            name = cms.string('pDoubleEGEle37_24'),
            collection = cms.PSet(
                objectType = cms.string('CL2Photons'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleTkEle
            name = cms.string('pDoubleTkEle25_12'),
            collection = cms.PSet(
                objectType = cms.string('CL2Electrons'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
    )
)
