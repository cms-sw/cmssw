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

# Step 1.5 menu, translated from Phase2-L1MenuTools configs/V50nano/rate_table/step1p5_menu_cfg.yml
# Path names follow the MenuTools seed names (L1_X -> L1T_X) for direct rate comparisons.

####### MUON SEEDS ###########

l1tSingleTkMuBarrel = l1tGTSingleObjectCond.clone(
    l1tGTtkMuonMedium.clone(
        minEta = cms.double(-0.83),
        maxEta = cms.double(0.83),
    ),
    regionsMinPt = get_object_thrs(13, "GMTTkMuons", "Medium"),
)
L1T_SingleTkMu_Barrel = cms.Path(l1tSingleTkMuBarrel)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkMu_Barrel")))

l1tSingleTkMu = l1tGTSingleObjectCond.clone(
    l1tGTtkMuonVLoose.clone(),
    regionsMinPt = get_object_thrs(25, "GMTTkMuons", "VLoose"),
)
L1T_SingleTkMu = cms.Path(l1tSingleTkMu)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkMu")))

l1tDoubleTkMu0er1p4SQOSdRMax1p4 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-1.4),
        maxEta = cms.double(1.4),
        regionsMinPt = get_object_thrs(1, "GMTTkMuons", "VLoose"),
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-1.4),
        maxEta = cms.double(1.4),
        regionsMinPt = get_object_thrs(1, "GMTTkMuons", "VLoose"),
    ),
    minDR = cms.double(0),
    maxDR = cms.double(1.4),
    maxDz = cms.double(1),
    os = cms.bool(True),
)
L1T_DoubleTkMu0er1p4_SQ_OS_dR_Max1p4 = cms.Path(l1tDoubleTkMu0er1p4SQOSdRMax1p4)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMu0er1p4_SQ_OS_dR_Max1p4")))

l1tDoubleTkMu4er2p0SQOSdRMax1p6 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-2.0),
        maxEta = cms.double(2.0),
        regionsMinPt = get_object_thrs(6, "GMTTkMuons", "VLoose"),
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-2.0),
        maxEta = cms.double(2.0),
        regionsMinPt = get_object_thrs(6, "GMTTkMuons", "VLoose"),
    ),
    minDR = cms.double(0),
    maxDR = cms.double(1.6),
    maxDz = cms.double(1),
    os = cms.bool(True),
)
L1T_DoubleTkMu4er2p0_SQ_OS_dR_Max1p6 = cms.Path(l1tDoubleTkMu4er2p0SQOSdRMax1p6)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMu4er2p0_SQ_OS_dR_Max1p6")))

l1tDoubleTkMu = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(10, "GMTTkMuons", "VLoose"),
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(10, "GMTTkMuons", "VLoose"),
    ),
    minDR = cms.double(0),
    maxDz = cms.double(1),
)
L1T_DoubleTkMu = cms.Path(l1tDoubleTkMu)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMu")))

l1tTripleTkMu = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
    ),
    collection3 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(5, "GMTTkMuons", "VLoose"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1),
    ),
    correl13 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1),
    ),
    correl23 = cms.PSet(
        minDR = cms.double(0),
    ),
)
L1T_TripleTkMu = cms.Path(l1tTripleTkMu)
algorithms.append(cms.PSet(expression = cms.string("L1T_TripleTkMu")))

# MenuTools requires |sum of charges| == 1, i.e. at least one opposite-sign pair.
# P2GT has no charge-sum cut, so this is the OR of three conditions with os on each pair.
_TripleTkMu42p50MassMax12Base = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(6, "GMTTkMuons", "VLoose"),
    ),
    collection2 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(4, "GMTTkMuons", "VLoose"),
    ),
    collection3 = l1tGTtkMuonVLoose.clone(
        regionsMinPt = get_object_thrs(1, "GMTTkMuons", "VLoose"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1),
    ),
    correl13 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1),
    ),
    correl23 = cms.PSet(
        minDR = cms.double(0),
    ),
    maxInvMass = cms.double(12),  # three-body mass
)
l1tTripleTkMu42p50OS12MassMax12 = _TripleTkMu42p50MassMax12Base.clone(
    correl12 = cms.PSet(minDR = cms.double(0), maxDz = cms.double(1), os = cms.bool(True)),
)
l1tTripleTkMu42p50OS13MassMax12 = _TripleTkMu42p50MassMax12Base.clone(
    correl13 = cms.PSet(minDR = cms.double(0), maxDz = cms.double(1), os = cms.bool(True)),
)
l1tTripleTkMu42p50OS23MassMax12 = _TripleTkMu42p50MassMax12Base.clone(
    correl23 = cms.PSet(minDR = cms.double(0), os = cms.bool(True)),
)
L1T_TripleTkMu_4_2p5_0_OS12_Mass_Max12 = cms.Path(l1tTripleTkMu42p50OS12MassMax12)
L1T_TripleTkMu_4_2p5_0_OS13_Mass_Max12 = cms.Path(l1tTripleTkMu42p50OS13MassMax12)
L1T_TripleTkMu_4_2p5_0_OS23_Mass_Max12 = cms.Path(l1tTripleTkMu42p50OS23MassMax12)
algorithms.append(cms.PSet(
    name = cms.string("L1T_TripleTkMu_4_2p5_0_OS_Mass_Max12"),
    expression = cms.string("L1T_TripleTkMu_4_2p5_0_OS12_Mass_Max12 or L1T_TripleTkMu_4_2p5_0_OS13_Mass_Max12 or L1T_TripleTkMu_4_2p5_0_OS23_Mass_Max12"),
))

####### EG and PHO SEEDS ###########

l1tSingleTkEle = l1tGTSingleObjectCond.clone(
    l1tGTtkElectron.clone(),
    regionsMinPt = get_object_thrs(42, "CL2Electrons", "NoIso"),
)
L1T_SingleTkEle = cms.Path(l1tSingleTkEle)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkEle")))

l1tSingleTkIsoPhoton = l1tGTSingleObjectCond.clone(
    l1tGTtkIsoPhoton.clone(),
    regionsMinPt = get_object_thrs(42, "CL2Photons", "Iso"),
)
L1T_SingleTkIsoPhoton = cms.Path(l1tSingleTkIsoPhoton)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkIsoPhoton")))

l1tSingleTkEleIso = l1tGTSingleObjectCond.clone(
    l1tGTtkIsoElectron.clone(),
    regionsMinPt = get_object_thrs(35, "CL2Electrons", "Iso"),
)
L1T_SingleTkEleIso = cms.Path(l1tSingleTkEleIso)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkEleIso")))

l1tDoubleTkEleer1p2dRMax0p6 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkElectron.clone(
        minEta = cms.double(-1.2),
        maxEta = cms.double(1.2),
        regionsMinPt = get_object_thrs(18, "CL2Electrons", "NoIso"),
    ),
    collection2 = l1tGTtkElectron.clone(
        minEta = cms.double(-1.2),
        maxEta = cms.double(1.2),
        regionsMinPt = get_object_thrs(14, "CL2Electrons", "NoIso"),
    ),
    minDR = cms.double(0),
    maxDR = cms.double(0.6),
    maxDz = cms.double(1),
)
L1T_DoubleTkEle_er1p2_dR_Max0p6 = cms.Path(l1tDoubleTkEleer1p2dRMax0p6)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEle_er1p2_dR_Max0p6")))

l1tDoubleTkEleer1p5dEtaMax1p5 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkElectron.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(18, "CL2Electrons", "NoIso"),
    ),
    collection2 = l1tGTtkElectron.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(18, "CL2Electrons", "NoIso"),
    ),
    maxDEta = cms.double(1.5),
    maxDz = cms.double(1),
)
L1T_DoubleTkEle_er1p5_dEta_Max1p5 = cms.Path(l1tDoubleTkEleer1p5dEtaMax1p5)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEle_er1p5_dEta_Max1p5")))

l1tDoubleTkEle = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkElectron.clone(
        regionsMinPt = get_object_thrs(30, "CL2Electrons", "NoIso"),
    ),
    collection2 = l1tGTtkElectron.clone(
        regionsMinPt = get_object_thrs(15, "CL2Electrons", "NoIso"),
    ),
    maxDz = cms.double(1),
)
L1T_DoubleTkEle = cms.Path(l1tDoubleTkEle)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEle")))

l1tDoubleTkPhoIso = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoPhoton.clone(
        regionsMinPt = get_object_thrs(30, "CL2Photons", "Iso"),
    ),
    collection2 = l1tGTtkIsoPhoton.clone(
        regionsMinPt = get_object_thrs(15, "CL2Photons", "Iso"),
    ),
)
L1T_DoubleTkPhoIso = cms.Path(l1tDoubleTkPhoIso)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkPhoIso")))

l1tDoubleTkPhoIsoer1p5 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoPhoton.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(24, "CL2Photons", "Iso"),
    ),
    collection2 = l1tGTtkIsoPhoton.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(15, "CL2Photons", "Iso"),
    ),
)
L1T_DoubleTkPhoIso_er1p5 = cms.Path(l1tDoubleTkPhoIsoer1p5)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkPhoIso_er1p5")))

l1tDoubleTkEleIsoer1p5 = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoElectron.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(24, "CL2Electrons", "Iso"),
    ),
    collection2 = l1tGTtkIsoElectron.clone(
        minEta = cms.double(-1.5),
        maxEta = cms.double(1.5),
        regionsMinPt = get_object_thrs(15, "CL2Electrons", "Iso"),
    ),
    maxDz = cms.double(1),
)
L1T_DoubleTkEleIso_er1p5 = cms.Path(l1tDoubleTkEleIsoer1p5)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEleIso_er1p5")))

# Standalone EG: as in Step 1, CL2 photons without isolation with the L1EG scalings
l1tSingleEGEle = l1tGTSingleObjectCond.clone(
    l1tGTtkPhoton.clone(),
    regionsMinPt = get_object_thrs(51, "L1EG", "default"),
)
L1T_SingleEGEle = cms.Path(l1tSingleEGEle)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleEGEle")))

l1tDoubleEGEle = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkPhoton.clone(
        regionsMinPt = get_object_thrs(37, "L1EG", "default"),
    ),
    collection2 = l1tGTtkPhoton.clone(
        regionsMinPt = get_object_thrs(24, "L1EG", "default"),
    ),
)
L1T_DoubleEGEle = cms.Path(l1tDoubleEGEle)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleEGEle")))

####### TAU SEEDS ###########

# L1_SingleTau (CaloTau >= 153, |eta| < 2.1) and L1_DoubleTau (CaloTau 92,92, |eta| < 2.1)
# are not implemented: there is no calo tau collection in the P2GT emulator (as for Step 1).

l1tDoubleIsoTau = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(58, "CL2Taus", "default"),
    ),
    collection2 = l1tGTnnTau.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(58, "CL2Taus", "default"),
    ),
)
L1T_DoubleIsoTau = cms.Path(l1tDoubleIsoTau)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTau")))
