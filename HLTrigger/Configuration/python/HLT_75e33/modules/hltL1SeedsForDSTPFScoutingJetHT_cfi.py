import FWCore.ParameterSet.Config as cms

hltL1SeedsForDSTPFScoutingJetHT = cms.EDFilter(
    "HLTP2GTSingleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    minN = cms.uint32(1),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pHTSum
            name = cms.string('pPuppiHT450'),
            collection = cms.PSet(
                objectType = cms.string('CL2HtSum'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pSingleJet
            name = cms.string('pSinglePuppiJet230'),
            collection = cms.PSet(
                objectType = cms.string('CL2JetsSC4'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleJet_Mass_Min1000
            name = cms.string('pDoublePuppiJet160_35_mass620'),
            collection = cms.PSet(
                objectType = cms.string('CL2JetsSC4'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        ),
        cms.PSet(
            # under customizeHLTforL1P2GTv0p0_2026: pDoubleJet_dEta_Max1p6 
            name = cms.string('pDoublePuppiJet112_112'),
            collection = cms.PSet(
                objectType = cms.string('CL2JetsSC4'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        )
        # [TODO] other potential seeds from L1 menu v0p0: 
        # pDoubleJet
        # pDoubleJet_Mass_Min250_dEta_Max1p5
        # pSinglePfJet8
    )
)
