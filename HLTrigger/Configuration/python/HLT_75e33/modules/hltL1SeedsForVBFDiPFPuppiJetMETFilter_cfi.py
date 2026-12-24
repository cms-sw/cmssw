import FWCore.ParameterSet.Config as cms

# L1 seed of the VBF + MET path (v0p0_2026 L1 menu): two L1 jets from pDoubleJet_METSum.
# With the step1_2024 L1 menu, customizeHLTforL1P2GTstep1_2024 replaces it with the inclusive
# VBF seed (hltL1SeedsForVBFDiPFPuppiJetFilter).
hltL1SeedsForVBFDiPFPuppiJetMETFilter = cms.EDFilter("HLTP2GTSingleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    minN = cms.uint32(2),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            name = cms.string('pDoubleJet_METSum'),
            collection = cms.PSet(
                objectType = cms.string('CL2JetsSC4'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        )
    )
)
