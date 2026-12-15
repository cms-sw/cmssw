import FWCore.ParameterSet.Config as cms

# L1 seed for VBF paths
# Seed of the default L1 menu (v0p0_2026):
# pDoubleJet_Mass_Min1000
# VBF paths for which v0p0_2026 has dedicated seeds (VBF+MET, VBF+lepton, VBF+tau) use their own
# hltL1SeedsForVBFDiPFPuppiJet{MET,Mu,Ele,Tau}Filter instead.
# With the step1_2024 L1 menu, customizeHLTforL1P2GTstep1_2024 re-maps it to the single VBF seed
# pDoublePuppiJet160_35_mass620, and uses it for all the VBF paths.
hltL1SeedsForVBFDiPFPuppiJetFilter = cms.EDFilter("HLTP2GTSingleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    minN = cms.uint32(2),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            name = cms.string('pDoubleJet_Mass_Min1000'),
            collection = cms.PSet(
                objectType = cms.string('CL2JetsSC4'),
                minPt = cms.double(0),
                maxAbsEta = cms.double(9999.)
            )
        )
    )
)
