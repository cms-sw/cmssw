import FWCore.ParameterSet.Config as cms

# ---------------------------------------------------------------------------
# L1 seed of the HT + quad-jet + triple b-tag paths.
#
# The v0p0_2026 L1 menu has no HT + quad-jet algorithm (step1_2024 has
# pPuppiHT400_pQuadJet70_55_40_40 = pPuppiHT400 and pQuadJet70_55_40_40):
# the paths are seeded by the HT sum seed alone,
#
#   pHTSum            -> l1tGTSingleObjectCond on CL2HtSum
#
# With the step1_2024 L1 menu, customizeHLTforL1P2GTstep1_2024 re-wires
# hltL1PuppiHT400 to pPuppiHT400_pQuadJet70_55_40_40 and adds the quad-jet
# leg (hltL1QuadJet70554040, an HLTP2GTQuadObjectFilter on CL2JetsSC4) after
# it, so that the path short-circuit provides the logical AND and the
# matched L1 jets are registered in the trigger event.
# ---------------------------------------------------------------------------

# CL2HtSum is a single-object collection (one entry per event), so minN=1
# and the pT threshold on the single entry is sufficient.
hltL1PuppiHT400 = cms.EDFilter("HLTP2GTSingleObjectFilter",
    saveTags         = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag("l1tGTAlgoBlockProducer"),
    minN             = cms.uint32(1),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            name       = cms.string("pHTSum"),
            collection = cms.PSet(
                objectType = cms.string("CL2HtSum"),
                minPt      = cms.double(0.),
                maxAbsEta  = cms.double(1e9),   # HT sums have no eta
            ),
        ),
    ),
)

# Use this cms.Sequence at the start of the HLT paths seeded by HT + quad-jet
hltL1SeedsForQuadPuppiJetTripleBtagFilter = cms.Sequence(
    hltL1PuppiHT400
)
