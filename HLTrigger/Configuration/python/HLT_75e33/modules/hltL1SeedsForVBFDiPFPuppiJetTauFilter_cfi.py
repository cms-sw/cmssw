import FWCore.ParameterSet.Config as cms

# L1 seed of the VBF + tau path (v0p0_2026 L1 menu): as for the other cross triggers, the gate
# is an HLTP2GTTripleObjectFilter that saves the two L1 jets and the L1 tau of pDoubleJet_IsoTau /
# pDoubleJet_IsoTau_Ext.
# With the step1_2024 L1 menu, customizeHLTforL1P2GTstep1_2024 replaces it with the inclusive
# VBF seed (hltL1SeedsForVBFDiPFPuppiJetFilter).
_noPairCuts = cms.PSet(
    minDR = cms.double(0.),
    maxDR = cms.double(1e9),
    minDEta = cms.double(-1.),
    minDPhi = cms.double(-1.),
    minInvMass = cms.double(0.),
    maxInvMass = cms.double(1e9),
)

_jets = cms.PSet(
    objectType = cms.string('CL2JetsSC4'),
    minPt = cms.double(0),
    maxAbsEta = cms.double(9999.)
)

hltL1SeedsForVBFDiPFPuppiJetTauFilter = cms.EDFilter("HLTP2GTTripleObjectFilter",
    saveTags = cms.bool(True),
    l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
    l1GTAlgos = cms.VPSet(
        cms.PSet(
            name = cms.string('pDoubleJet_IsoTau'),
            collection1 = _jets.clone(),
            collection2 = _jets.clone(),
            collection3 = _jets.clone(objectType = 'CL2Taus'),
            cuts12 = _noPairCuts.clone(),
            cuts13 = _noPairCuts.clone(),
            cuts23 = _noPairCuts.clone()
        ),
        cms.PSet(
            name = cms.string('pDoubleJet_IsoTau_Ext'),
            collection1 = _jets.clone(),
            collection2 = _jets.clone(),
            collection3 = _jets.clone(objectType = 'CL2Taus'),
            cuts12 = _noPairCuts.clone(),
            cuts13 = _noPairCuts.clone(),
            cuts23 = _noPairCuts.clone()
        )
    )
)
