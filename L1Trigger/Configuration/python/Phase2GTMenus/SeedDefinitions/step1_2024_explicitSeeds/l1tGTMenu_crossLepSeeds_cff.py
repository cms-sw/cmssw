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

from L1Trigger.Configuration.Phase2GTMenus.SeedDefinitions.step1_2024_explicitSeeds.l1tGTObject_constants import *

l1tTkMuonTkIsoEle720 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(7,7,7), # no scaling used below 8 GeV
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(20, "CL2Electrons","Iso"),
        regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","Iso"),
    ),
    maxDz = cms.double(1),
)
L1T_TkMuonTkIsoEle7_20 = cms.Path(l1tTkMuonTkIsoEle720)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMuonTkIsoEle7_20")))

l1tTkMuonTkEle723 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(7,7,7), # no scaling used below 8 GeV
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(23, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIso"),
    ),
    maxDz = cms.double(1),
)
L1T_TkMuonTkEle7_23 = cms.Path(l1tTkMuonTkEle723)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMuonTkEle7_23")))

l1tTkEleTkMuon1020 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(36, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIso"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt = get_object_thrs(20, "GMTTkMuons","VLoose"),
        qualityFlags = get_object_ids("GMTTkMuons","VLoose"),
    ),
    maxDz = cms.double(1),
)
L1T_TkEleTkMuon10_20 = cms.Path(l1tTkEleTkMuon1020)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkEleTkMuon10_20")))

l1tTkMuonDoubleTkEle61717 = l1tGTTripleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(6,6,6),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(17, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(17, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
    ),
    correl12 = cms.PSet(
        maxDz = cms.double(1)
    ),
    correl13 = cms.PSet(
        maxDz = cms.double(1)
    ),
)
L1T_TkMuonDoubleTkEle6_17_17 = cms.Path(l1tTkMuonDoubleTkEle61717)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMuonDoubleTkEle6_17_17")))

l1tDoubleTkMuonTkEle559 = l1tGTTripleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(5,5,5),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(5,5,5),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(9, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),

    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1)
    ),
    correl13 = cms.PSet(
        maxDz = cms.double(1)
    ),
)
L1T_DoubleTkMuonTkEle5_5_9 = cms.Path(l1tDoubleTkMuonTkEle559)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMuonTkEle5_5_9")))

l1tPuppiTauTkMuon4218 = l1tGTDoubleObjectCond.clone(  ###NB We need puppivertex here
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt = get_object_thrs(18, "GMTTkMuons","VLoose"),
        qualityFlags = get_object_ids("GMTTkMuons","VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0) # primary vertex index (choose 0) 
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Taus"),
        regionsMinPt = get_object_thrs(42, "CL2Taus","default"),
        minQualityScore = get_object_ids("CL2Taus","default")
    ),
)
L1T_PuppiTauTkMuon42_18 = cms.Path(l1tPuppiTauTkMuon4218)
algorithms.append(cms.PSet(expression = cms.string("L1T_PuppiTauTkMuon42_18")))

l1tPuppiTauTkIsoEle4522 = l1tGTDoubleObjectCond.clone(  ###NB We need puppivertex here
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(22, "CL2Electrons","Iso"),
        regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0) # primary vertex index (choose 0) 
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Taus"),
        regionsMinPt = get_object_thrs(45, "CL2Taus","default"),
        minQualityScore = get_object_ids("CL2Taus","default")
    ),
)
L1T_PuppiTauTkIsoEle45_22 = cms.Path(l1tPuppiTauTkIsoEle4522)
algorithms.append(cms.PSet(expression = cms.string("L1T_PuppiTauTkIsoEle45_22")))


