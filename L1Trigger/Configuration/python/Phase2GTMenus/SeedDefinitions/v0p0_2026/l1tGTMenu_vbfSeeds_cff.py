import FWCore.ParameterSet.Config as cms

############################################################
# L1 Global Trigger Emulation
############################################################

# Conditions

from L1Trigger.Phase2L1GT.l1tGTProducer_cff import l1tGTProducer

from L1Trigger.Phase2L1GT.l1tGTSingleObjectCond_cfi import l1tGTSingleObjectCond
from L1Trigger.Phase2L1GT.l1tGTDoubleObjectCond_cfi import l1tGTDoubleObjectCond
from L1Trigger.Phase2L1GT.l1tGTTripleObjectCond_cfi import l1tGTTripleObjectCond
from L1Trigger.Phase2L1GT.l1tGTQuadObjectCond_cfi import l1tGTQuadObjectCond

from L1Trigger.Phase2L1GT.l1tGTAlgoBlockProducer_cff import algorithms

from L1Trigger.Configuration.Phase2GTMenus.SeedDefinitions.v0p0_2026.l1tGTObject_constants import *
from L1Trigger.Configuration.Phase2GTMenus.SeedDefinitions.v0p0_2026.l1tGTMenuObjects_cff import *

####### VBF SEEDS ###########

l1tDoubleJetMassMin1000 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(145, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(70, "CL2JetsSC4", "default"),
    ),
    minInvMass = cms.double(1000),
)
L1T_DoubleJet_Mass_Min1000 = cms.Path(l1tDoubleJetMassMin1000)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_Mass_Min1000")))

l1tDoubleJetIsoTau = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(61, "CL2Taus", "default"),
    ),
    correl12 = cms.PSet(
        minInvMass = cms.double(600),
    ),
    correl13 = cms.PSet(
        minDR = cms.double(0.5),
    ),
    correl23 = cms.PSet(
        minDR = cms.double(0.5),
    ),
)
L1T_DoubleJet_IsoTau = cms.Path(l1tDoubleJetIsoTau)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_IsoTau")))

l1tDoubleJetTkEleIso = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTtkIsoElectron.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(24, "CL2Electrons", "Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    correl12 = cms.PSet(
        minInvMass = cms.double(550),
    ),
)
L1T_DoubleJet_TkEleIso = cms.Path(l1tDoubleJetTkEleIso)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_TkEleIso")))

l1tDoubleJetTkMu = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(133, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(83, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    correl12 = cms.PSet(
        minInvMass = cms.double(700),
    ),
)
L1T_DoubleJet_TkMu = cms.Path(l1tDoubleJetTkMu)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_TkMu")))

l1tDoubleJetMETSum = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(118, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(83, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTEtSum.clone(
        minPt = get_object_thrs(176, "CL2EtSum", "default"),
    ),
    correl12 = cms.PSet(
        minInvMass = cms.double(600),
    ),
)
L1T_DoubleJet_METSum = cms.Path(l1tDoubleJetMETSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_METSum")))
