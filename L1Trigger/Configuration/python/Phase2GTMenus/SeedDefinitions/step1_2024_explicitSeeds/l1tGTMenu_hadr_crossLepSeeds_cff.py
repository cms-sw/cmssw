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

l1tTkMuonPuppiHT6320 = l1tGTDoubleObjectCond.clone( #needs z0 with the puppivertex
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(6,6,6),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0) 
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
        minScalarSumPt = get_object_thrs(320, "CL2HtSum","HT"),
    ),
)
L1T_TkMuonPuppiHT6_320 = cms.Path(l1tTkMuonPuppiHT6320)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkMuonPuppiHT6_320")))


l1tTkMuTriPuppiJetdRMaxDoubleJetdEtaMax = l1tGTQuadObjectCond.clone( #needs z0 between muon and puppivertex
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt = get_object_thrs(12, "GMTTkMuons","VLoose"),
        qualityFlags = get_object_ids("GMTTkMuons","VLoose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        minPt = cms.double(25) #safety cut
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        minPt = cms.double(25) #safety cut
    ),
    collection4 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        minPt = cms.double(25) #safety cut
    ),
    correl12 = cms.PSet(
        maxDR = cms.double(0.4),
    ),
    correl34 = cms.PSet(
        maxDEta = cms.double(1.6)
    ),
)
L1T_TkMuTriPuppiJet_12_40_dRMax_DoubleJet_dEtaMax = cms.Path(l1tTkMuTriPuppiJetdRMaxDoubleJetdEtaMax)
algorithms.append(cms.PSet(expression=cms.string("L1T_TkMuTriPuppiJet_12_40_dRMax_DoubleJet_dEtaMax")))

l1tTkMuPuppiJetPuppiMet = l1tGTTripleObjectCond.clone( #needs z0 between muon and puppivertex
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(3,3,3),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        regionsMinPt = get_object_thrs(110, "CL2JetsSC4", "default"),
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2EtSum"),
        minPt = get_object_thrs(120, "CL2EtSum","default"),
    ),
)
L1T_TkMuPuppiJetPuppiMet_3_110_120 = cms.Path(l1tTkMuPuppiJetPuppiMet)
algorithms.append(cms.PSet(expression=cms.string("L1T_TkMuPuppiJetPuppiMet_3_110_120")))


l1tDoubleTkMuPuppiJetPuppiMet = l1tGTQuadObjectCond.clone( #needs z0 between puppivertex and muon
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(3,3,3),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(3,3,3),
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        regionsMinPt = get_object_thrs(60, "CL2JetsSC4", "default"),
    ),
    collection4 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2EtSum"),        
        minPt = get_object_thrs(130, "CL2EtSum","default"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
    )
)
L1T_DoubleTkMuPuppiJetPuppiMet_3_3_60_130 = cms.Path(l1tDoubleTkMuPuppiJetPuppiMet)
algorithms.append(cms.PSet(expression=cms.string("L1T_DoubleTkMuPuppiJetPuppiMet_3_3_60_130")))


l1tDoubleTkMuPuppiHT = l1tGTTripleObjectCond.clone( #needs z0 between puppivertex and muon
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(3,3,3),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "GMTTkMuons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("GMTTkMuons"),
        regionsMinPt=cms.vdouble(3,3,3),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
        qualityFlags = get_object_ids("GMTTkMuons","Loose"),
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
        minScalarSumPt = get_object_thrs(300, "CL2HtSum","HT"),
    ),
    correl12 = cms.PSet(
        minDR = cms.double(0),
    )
)
L1T_DoubleTkMuPuppiHT_3_3_300 = cms.Path(l1tDoubleTkMuPuppiHT)

algorithms.append(cms.PSet(expression=cms.string("L1T_DoubleTkMuPuppiHT_3_3_300")))


l1tDoubleTkElePuppiHT = l1tGTTripleObjectCond.clone( #needs z0 between puppivertex and muon
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(8, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(8, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIsoLowPt"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
        minScalarSumPt = get_object_thrs(390, "CL2HtSum","HT"),
    ),
)
L1T_DoubleTkElePuppiHT_8_8_390 = cms.Path(l1tDoubleTkElePuppiHT)

algorithms.append(cms.PSet(expression=cms.string("L1T_DoubleTkElePuppiHT_8_8_390")))


l1tTkEleIsoPuppiHT = l1tGTDoubleObjectCond.clone( #missing z0 between electron and puppivertex
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(26, "CL2Electrons","Iso"),
        regionsMaxRelIsolationPt = get_object_isos("CL2Electrons","Iso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
        minScalarSumPt = get_object_thrs(190, "CL2HtSum","HT"),
    ),
)
L1T_TkEleIsoPuppiHT_26_190 = cms.Path(l1tTkEleIsoPuppiHT)
algorithms.append(cms.PSet(expression = cms.string("L1T_TkEleIsoPuppiHT_26_190")))


l1tTkElePuppiJetMinDR = l1tGTDoubleObjectCond.clone( #missing z0 between electron and puppivertex
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Electrons"),
        minEta = cms.double(-2.1),
        maxEta = cms.double(2.1),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Electrons"),
        regionsMinPt = get_object_thrs(28, "CL2Electrons","NoIso"),
        regionsQualityFlags = get_object_ids("CL2Electrons","NoIso"),
        maxPrimVertDz = cms.double(1), # in cm
        primVertex = cms.uint32(0), # primary vertex index (choose 0)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2JetsSC4"),
        minPt = cms.double(25) #safety cut
    ),
    minDR = cms.double(0.3)
)
L1T_TkElePuppiJet_28_40_MinDR = cms.Path(l1tTkElePuppiJetMinDR)

algorithms.append(cms.PSet(expression=cms.string("L1T_TkElePuppiJet_28_40_MinDR")))



l1tNNPuppiTauPuppiMet = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2Taus"),
        minEta = cms.double(-2.172),
        maxEta = cms.double(2.172),
        regionsAbsEtaLowerBounds = get_object_etalowbounds("CL2Taus"),
        regionsMinPt = get_object_thrs(55, "CL2Taus","default"),
        minQualityScore = get_object_ids("CL2Taus","default")
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2EtSum"),
        minPt = get_object_thrs(190, "CL2EtSum","default"),
    ),
    
)
L1T_NNPuppiTauPuppiMet_55_190 = cms.Path(l1tNNPuppiTauPuppiMet)

algorithms.append(cms.PSet(expression=cms.string("L1T_NNPuppiTauPuppiMet_55_190")))

