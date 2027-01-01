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

####### MUON SEEDS ###########

#        regionsAbsEtaLowerBounds=cms.vdouble(0,1.2,3),
#        regionsMinPt=cms.vdouble(12,14,15)


l1tSingleTkMuon22 = l1tGTSingleObjectCond.clone(
    tag =  cms.InputTag("l1tGTProducer", "GMTTkMuons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds=cms.vdouble(0,0.83,1.24),
    regionsMinPt=cms.vdouble(20,20,20)
)
L1T_SingleTkMuon22 = cms.Path(l1tSingleTkMuon22)
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkMuon22")))

l1tDoubleTkMuon157 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,0.83,1.24),
        regionsMinPt=cms.vdouble(13,13,13)

    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,0.83,1.24),
        regionsMinPt=cms.vdouble(7,7,7),
        qualityFlags = cms.uint32(0b0001)
    ),
    maxDz = cms.double(1),
    minDR = cms.double(0),
)
L1T_DoubleTkMuon15_7 = cms.Path(l1tDoubleTkMuon157)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleTkMuon15_7")))

l1tTripleTkMuon533 = l1tGTTripleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(5),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = cms.uint32(0b0001)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(3),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = cms.uint32(0b0001)
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minPt = cms.double(3),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        qualityFlags = cms.uint32(0b0001)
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
    regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
    regionsMinPt=cms.vdouble(41,40),
    regionsQualityFlags=cms.vuint32(0b0010,0b0100),
)
L1T_SingleEGEle51 = cms.Path(l1tSingleEGEle51) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleEGEle51")))

l1tDoubleEGEle3724 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(29,28),
        regionsQualityFlags=cms.vuint32(0b0010,0b0100),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(18,18),
        regionsQualityFlags=cms.vuint32(0b0010,0b0100),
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
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(18,17),
        regionsMaxRelIsolationPt = cms.vdouble(0.13,0.28)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(8,8),
        regionsQualityFlags=cms.vuint32(0b0010,0b0100)
    ),
    minDR = cms.double(0.1),
)
L1T_IsoTkEleEGEle22_12 = cms.Path(l1tIsoTkEleEGEle2212)
algorithms.append(cms.PSet(expression = cms.string("L1T_IsoTkEleEGEle22_12")))

l1tSingleTkEle36 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
    regionsMinPt=cms.vdouble(30,29),
    regionsQualityFlags=cms.vuint32(0b0010,0b0010)
)
L1T_SingleTkEle36 = cms.Path(l1tSingleTkEle36) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleTkEle36")))

l1tSingleIsoTkEle28 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
    regionsMinPt=cms.vdouble(23,22),
    regionsMaxRelIsolationPt = cms.vdouble(0.13,0.28)
)
L1T_SingleIsoTkEle28 = cms.Path(l1tSingleIsoTkEle28) 
algorithms.append(cms.PSet(expression = cms.string("L1T_SingleIsoTkEle28")))

l1tSingleIsoTkPho36 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
    regionsMinPt=cms.vdouble(30,29),
    regionsQualityFlags=cms.vuint32(0b0010,0b0100),
    regionsMaxRelIsolationPt = cms.vdouble(0.25,0.205)
)
L1T_SingleIsoTkPho36 = cms.Path(l1tSingleIsoTkPho36) 

algorithms.append(cms.PSet(expression=cms.string("L1T_SingleIsoTkPho36")))

l1tDoubleTkEle2512 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(20,20),
        regionsQualityFlags=cms.vuint32(0b0010,0b0000)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(9,9),
        regionsQualityFlags=cms.vuint32(0b0010,0b0000)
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
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(18,16),
        regionsQualityFlags=cms.vuint32(0b0010,0b0100),
        regionsMaxRelIsolationPt = cms.vdouble(0.25,0.205)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Photons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.479),
        regionsMinPt=cms.vdouble(8,7),
        regionsQualityFlags=cms.vuint32(0b0010,0b0100),
        regionsMaxRelIsolationPt = cms.vdouble(0.25,0.205)
    ),
)
L1T_DoubleIsoTkPho22_12 = cms.Path(l1tDoubleIsoTkPho2212)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoubleIsoTkPho22_12")))

l1tDoublePuppiTau5252 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(28,20),
        minQualityScore = cms.uint32(225),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(28,20),
        minQualityScore = cms.uint32(225),
    ),
    minDR = cms.double(0.5),
)
L1T_DoublePuppiTau52_52 = cms.Path(l1tDoublePuppiTau5252)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoublePuppiTau52_52")))

