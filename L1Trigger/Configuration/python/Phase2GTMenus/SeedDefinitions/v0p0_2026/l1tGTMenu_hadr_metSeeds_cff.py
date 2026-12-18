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

####### JET, MET, HT ###########

l1tSingleJet = l1tGTSingleObjectCond.clone(
    l1tGTsc4Jet_er5.clone(),
    regionsMinPt = get_object_thrs(228, "CL2JetsSC4", "default"),
)
L1T_SingleJet = cms.Path(l1tSingleJet)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleJet")))

l1tDoubleJetMassMin250dEtaMax1p5 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(78, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(78, "CL2JetsSC4", "default"),
    ),
    minInvMass = cms.double(250),
    maxDEta = cms.double(1.5),
)
L1T_DoubleJet_Mass_Min250_dEta_Max1p5 = cms.Path(l1tDoubleJetMassMin250dEtaMax1p5)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_Mass_Min250_dEta_Max1p5")))

l1tDoubleJetdEtaMax1p6 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.3),
        maxEta = cms.double(2.3),
        regionsMinPt = get_object_thrs(160, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.3),
        maxEta = cms.double(2.3),
        regionsMinPt = get_object_thrs(160, "CL2JetsSC4", "default"),
    ),
    maxDEta = cms.double(1.6),
)
L1T_DoubleJet_dEta_Max1p6 = cms.Path(l1tDoubleJetdEtaMax1p6)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_dEta_Max1p6")))

l1tDoubleJet = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(198, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(198, "CL2JetsSC4", "default"),
    ),
)
L1T_DoubleJet = cms.Path(l1tDoubleJet)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet")))

l1tHTSum = l1tGTSingleObjectCond.clone(
    l1tGTHtSum.clone(),
    minScalarSumPt = get_object_thrs(378, "CL2HtSum", "HT"),
)
L1T_HTSum = cms.Path(l1tHTSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_HTSum")))

l1tMETSum = l1tGTSingleObjectCond.clone(
    l1tGTEtSum.clone(),
    minPt = get_object_thrs(210, "CL2EtSum", "default"),
)
L1T_METSum = cms.Path(l1tMETSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_METSum")))
