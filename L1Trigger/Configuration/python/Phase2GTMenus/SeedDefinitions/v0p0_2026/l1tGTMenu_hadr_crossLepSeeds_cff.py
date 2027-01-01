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

# In MenuTools these seeds include an L1PV leg with |z0(lepton) - z0(PV)| < 1 cm,
# implemented here as maxPrimVertDz on each lepton leg w.r.t. the leading primary vertex.

####### CROSS LEPTON-HADRONIC SEEDS ###########

l1tTkMu6HTSum240 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(8, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(329, "CL2HtSum", "HT"),
    ),
)
L1T_TkMu6_HTSum240 = cms.Path(l1tTkMu6HTSum240)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMu6_HTSum240")))

l1tTkMu12HTSum150 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(15, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(219, "CL2HtSum", "HT"),
    ),
)
L1T_TkMu12_HTSum150 = cms.Path(l1tTkMu12HTSum150)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMu12_HTSum150")))

l1tDoubleTkMuHTSum = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(305, "CL2HtSum", "HT"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
    ),
)
L1T_DoubleTkMu_HTSum = cms.Path(l1tDoubleTkMuHTSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMu_HTSum")))

l1tTkMuIsoTau = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(21, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(55, "CL2Taus", "default"),
    ),
)
L1T_TkMu_IsoTau = cms.Path(l1tTkMuIsoTau)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMu_IsoTau")))

l1tTkMuJetMETSum = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(148, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTEtSum.clone(
        minPt = get_object_thrs(143, "CL2EtSum", "default"),
    ),
)
L1T_TkMu_Jet_METSum = cms.Path(l1tTkMuJetMETSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMu_Jet_METSum")))

l1tDoubleTkMuMETSumHTSum = l1tGTQuadObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = l1tGTEtSum.clone(
        minPt = get_object_thrs(143, "CL2EtSum", "default"),
    ),
    collection4 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(109, "CL2HtSum", "HT"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
    ),
)
L1T_DoubleTkMu_METSum_HTSum = cms.Path(l1tDoubleTkMuMETSumHTSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMu_METSum_HTSum")))

# The jet must be within dR < 0.8 of either muon: OR of two conditions
l1tDoubleTkMuJetMu1 = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(1, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(1, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = l1tGTsc4Jet.clone(
        minEta = cms.double(-2.5),
        maxEta = cms.double(2.5),
        regionsMinPt = get_object_thrs(138, "CL2JetsSC4", "default"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
        maxDR = cms.double(1.6),
    ),
    correl13 = cms.PSet(
        maxDR = cms.double(0.8),
    ),
)
l1tDoubleTkMuJetMu2 = l1tDoubleTkMuJetMu1.clone(
    correl13 = cms.PSet(),
    correl23 = cms.PSet(
        maxDR = cms.double(0.8),
    ),
)
L1T_DoubleTkMu_Jet_Mu1 = cms.Path(l1tDoubleTkMuJetMu1)
L1T_DoubleTkMu_Jet_Mu2 = cms.Path(l1tDoubleTkMuJetMu2)
algorithms.append(cms.PSet(
    name = cms.string("L1T_DoubleTkMu_Jet"),
    expression = cms.string("L1T_DoubleTkMu_Jet_Mu1 or L1T_DoubleTkMu_Jet_Mu2"),
))

l1tDoubleTkEleHTSum = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkElectron.clone(
        regionsMinPt = get_object_thrs(11, "CL2Electrons", "NoIso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTtkElectron.clone(
        regionsMinPt = get_object_thrs(11, "CL2Electrons", "NoIso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(402, "CL2HtSum", "HT"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
    ),
)
L1T_DoubleTkEle_HTSum = cms.Path(l1tDoubleTkEleHTSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEle_HTSum")))

l1tTkEleIsoIsoTau = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoElectron.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(26, "CL2Electrons", "Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(56, "CL2Taus", "default"),
    ),
    minDR = cms.double(0.3),
)
L1T_TkEleIso_IsoTau = cms.Path(l1tTkEleIsoIsoTau)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkEleIso_IsoTau")))

l1tTkEleIsoHTSum = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoElectron.clone(
        regionsMinPt = get_object_thrs(17, "CL2Electrons", "Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTHtSum.clone(
        minScalarSumPt = get_object_thrs(280, "CL2HtSum", "HT"),
    ),
)
L1T_TkEleIso_HTSum = cms.Path(l1tTkEleIsoHTSum)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkEleIso_HTSum")))

####### CROSS HADRONIC SEEDS ###########

l1tDoubleIsoTauJet = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(58, "CL2Taus", "default"),
    ),
    collection2 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(56, "CL2Taus", "default"),
    ),
    collection3 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(103, "CL2JetsSC4", "default"),
    ),
    correl13 = cms.PSet(
        minDR = cms.double(0.5),
    ),
    correl23 = cms.PSet(
        minDR = cms.double(0.5),
    ),
)
L1T_DoubleIsoTau_Jet = cms.Path(l1tDoubleIsoTauJet)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTau_Jet")))
