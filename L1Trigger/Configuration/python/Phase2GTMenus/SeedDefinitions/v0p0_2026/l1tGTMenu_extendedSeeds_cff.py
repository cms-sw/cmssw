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

# Extended-eta seeds of the v0p0 menu, from Phase2-L1MenuTools configs/V50nano/rate_table/v0p0_menu_cfg.yml.
# Thresholds use the "extended" scalings, derived for the extended eta acceptance.
# L1_SingleTau_Ext and L1_DoubleTau_Ext are not implemented: there is no calo tau collection in P2GT.

####### PUPPI TAU SEEDS, |eta| < 2.4 ###########

l1tDoubleIsoTauExt = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(58, "CL2Taus", "extended"),
    ),
    collection2 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(58, "CL2Taus", "extended"),
    ),
)
L1T_DoubleIsoTau_Ext = cms.Path(l1tDoubleIsoTauExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTau_Ext")))

l1tTkMuIsoTauExt = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkMuonVLoose.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(21, "GMTTkMuons", "VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(55, "CL2Taus", "extended"),
    ),
)
L1T_TkMu_IsoTau_Ext = cms.Path(l1tTkMuIsoTauExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMu_IsoTau_Ext")))

l1tTkEleIsoIsoTauExt = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkIsoElectron.clone(
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsMinPt = get_object_thrs(26, "CL2Electrons", "Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(56, "CL2Taus", "extended"),
    ),
    minDR = cms.double(0.3),
)
L1T_TkEleIso_IsoTau_Ext = cms.Path(l1tTkEleIsoIsoTauExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkEleIso_IsoTau_Ext")))

l1tDoubleIsoTauExtJet = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(58, "CL2Taus", "extended"),
    ),
    collection2 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(56, "CL2Taus", "extended"),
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
L1T_DoubleIsoTau_Ext_Jet = cms.Path(l1tDoubleIsoTauExtJet)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTau_Ext_Jet")))

l1tDoubleJetIsoTauExt = l1tGTTripleObjectCond.clone(
    collection1 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection2 = l1tGTsc4Jet_er5.clone(
        regionsMinPt = get_object_thrs(93, "CL2JetsSC4", "default"),
    ),
    collection3 = l1tGTnnTauExt.clone(
        regionsMinPt = get_object_thrs(61, "CL2Taus", "extended"),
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
L1T_DoubleJet_IsoTau_Ext = cms.Path(l1tDoubleJetIsoTauExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleJet_IsoTau_Ext")))

####### STANDALONE EG SEEDS, |eta| < 3.0 ###########
# As for l1tSingleEGEle/l1tDoubleEGEle: CL2 photons without isolation stand in for standalone EG,
# with the L1EG scalings.

l1tSingleEGEleExt = l1tGTSingleObjectCond.clone(
    l1tGTtkPhotonExt.clone(),
    regionsMinPt = get_object_thrs(51, "L1EG", "extended"),
)
L1T_SingleEGEle_Ext = cms.Path(l1tSingleEGEleExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleEGEle_Ext")))

l1tDoubleEGEleExt = l1tGTDoubleObjectCond.clone(
    collection1 = l1tGTtkPhotonExt.clone(
        regionsMinPt = get_object_thrs(37, "L1EG", "extended"),
    ),
    collection2 = l1tGTtkPhotonExt.clone(
        regionsMinPt = get_object_thrs(24, "L1EG", "extended"),
    ),
)
L1T_DoubleEGEle_Ext = cms.Path(l1tDoubleEGEleExt)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleEGEle_Ext")))
