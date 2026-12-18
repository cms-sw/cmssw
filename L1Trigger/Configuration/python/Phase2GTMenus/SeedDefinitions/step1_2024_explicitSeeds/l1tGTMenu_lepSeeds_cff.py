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

####### MUON SEEDS ###########

#        regionsAbsEtaLowerBounds=cms.vdouble(0,1.2,3),
#        regionsMinPt=cms.vdouble(12,14,15)


l1tSingleTkMuon22 = l1tGTSingleObjectCond.clone(
    tag =  cms.InputTag("l1tGTProducer", "GMTTkMuons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
    regionsMinPt = get_object_thrs(22, "GMTTkMuons","VLoose"),
    qualityFlags = get_object_ids("GMTTkMuons","VLoose"),
)
L1T_SingleTkMuon22 = cms.Path(l1tSingleTkMuon22)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkMuon22")))

l1tDoubleTkMuon157 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt = get_object_thrs(15, "GMTTkMuons","VLoose"),
        qualityFlags = get_object_ids("GMTTkMuons","VLoose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(7,7,7), # no scaling used below 8 GeV
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    maxDz = cms.double(1),
    minDR = cms.double(0),
)
L1T_DoubleTkMuon15_7 = cms.Path(l1tDoubleTkMuon157)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMuon15_7")))

l1tTripleTkMuon533 = l1tGTTripleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(5), # no scaling used below 8 GeV
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(3),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(3),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1)
    ),
    correl13 = cms.PSet(
        minDR = cms.double(0),
        maxDz = cms.double(1)
    ),
    correl23 = cms.PSet(
        minDR = cms.double(0),
    )
)
L1T_TripleTkMuon5_3_3 = cms.Path(l1tTripleTkMuon533)
algorithms.append(cms.PSet(expression = cms.string("L1T_TripleTkMuon5_3_3")))

####### EG and PHO seeds ###########

l1tSingleEGEle51 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
    regionsMinPt = get_object_thrs(51, "CL2Photons","Iso"),
    regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
)
L1T_SingleEGEle51 = cms.Path(l1tSingleEGEle51) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleEGEle51")))

l1tDoubleEGEle3724 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
        regionsMinPt = get_object_thrs(37, "CL2Photons","Iso"),
        regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
        regionsMinPt = get_object_thrs(24, "CL2Photons","Iso"), 
        regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
    ),
    minDR = cms.double(0.1),
)
L1T_DoubleEGEle37_24 = cms.Path(l1tDoubleEGEle3724)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleEGEle37_24")))

l1tIsoTkEleEGEle2212 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(22, "CL2Electrons","Iso"),
        regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","Iso"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
        regionsMinPt = get_object_thrs(12, "CL2Photons","Iso"),
        regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
    ),
    minDR = cms.double(0.1),
)
L1T_IsoTkEleEGEle22_12 = cms.Path(l1tIsoTkEleEGEle2212)
algorithms.append(cms.PSet(expression = cms.string("L1T_IsoTkEleEGEle22_12")))

l1tSingleTkEle36 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
    regionsMinPt = get_object_thrs(36, "CL2Electrons","NoIso"),
    regionsQualityFlags = get_object_ids("CL2Electrons","NoIso"),
    # regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","NoIso"),

)
L1T_SingleTkEle36 = cms.Path(l1tSingleTkEle36) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkEle36")))

l1tSingleIsoTkEle28 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
    regionsMinPt = get_object_thrs(28, "CL2Electrons","Iso"),
    # regionsQualityFlags = get_object_ids("CL2Electrons","Iso"),
    regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","Iso"),
)
L1T_SingleIsoTkEle28 = cms.Path(l1tSingleIsoTkEle28) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleIsoTkEle28")))

l1tSingleIsoTkPho36 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
    regionsMinPt = get_object_thrs(36, "CL2Photons","Iso"),
    regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
    regionsMaxRelIsolationPt = get_object_isos("CL2Photons","Iso"),
)
L1T_SingleIsoTkPho36 = cms.Path(l1tSingleIsoTkPho36) 

algorithms.append(cms.PSet(expression=cms.string("L1T_SingleIsoTkPho36")))

l1tDoubleTkEle2512 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(25, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(12, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
    ),
    maxDz = cms.double(1),
)
L1T_DoubleTkEle25_12 = cms.Path(l1tDoubleTkEle2512)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkEle25_12")))

l1tDoubleIsoTkPho2212 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
        regionsMinPt = get_object_thrs(22, "CL2Photons","Iso"),
        regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
        regionsMaxRelIsolationPt = cms.vdouble(
            get_object_isos("CL2Photons","Iso")
        )
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Photons"),
        regionsMinPt = get_object_thrs(12, "CL2Photons","Iso"),
        regionsQualityFlags = get_object_ids("CL2Photons","Iso"),
        regionsMaxRelIsolationPt = get_object_isos("CL2Photons","Iso")
    ),
)
L1T_DoubleIsoTkPho22_12 = cms.Path(l1tDoubleIsoTkPho2212)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTkPho22_12")))

l1tDoublePuppiTau5252 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Taus"),
        regionsMinPt = get_object_thrs(52, "CL2Taus","default"),
        minQualityScore = get_object_ids("CL2Taus","default")
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Taus"),
        regionsMinPt = get_object_thrs(52, "CL2Taus","default"),
        minQualityScore = get_object_ids("CL2Taus","default")
    ),
    minDR = cms.double(0.5),
)
L1T_DoublePuppiTau52_52 = cms.Path(l1tDoublePuppiTau5252)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoublePuppiTau52_52")))

