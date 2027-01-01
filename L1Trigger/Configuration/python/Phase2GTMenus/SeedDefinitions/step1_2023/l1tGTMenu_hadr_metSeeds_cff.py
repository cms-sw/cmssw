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

####### JET, MET, HT ###########

l1tSinglePuppiJet230 = l1tGTSingleObjectCond.clone(
    tag =  cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
    minEta = cms.double(-2.4),
    maxEta = cms.double(2.4),
    regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
    regionsMinPt=cms.vdouble(160,108) 
)
L1T_SinglePuppiJet230 = cms.Path(l1tSinglePuppiJet230)
algorithms.append(cms.PSet(expression = cms.string("L1T_SinglePuppiJet230")))

l1tDoublePuppiJet112112 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(70,51)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(70,51)
    ),
    maxDEta = cms.double(1.6),
)
L1T_DoublePuppiJet112_112 = cms.Path(l1tDoublePuppiJet112112)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoublePuppiJet112_112")))

l1tDoublePuppiJet16035Mass620 = l1tGTDoubleObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-5),
        maxEta = cms.double(5),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(107,74)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-5),
        maxEta = cms.double(5),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(25,25) #safety cut, in truth 11 and 13 GeV
    ),
    minInvMass = cms.double(620),
)
L1T_DoublePuppiJet160_35_mass620 = cms.Path(l1tDoublePuppiJet16035Mass620)
algorithms.append(cms.PSet(expression = cms.string("L1T_DoublePuppiJet160_35_mass620")))


l1tPuppiHT450 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
    minScalarSumPt = cms.double(371)
)
L1T_PuppiHT450 = cms.Path(l1tPuppiHT450)
algorithms.append(cms.PSet(expression = cms.string("L1T_PuppiHT450")))

l1tPuppiMHT140 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
    minPt = cms.double(133)
)
L1T_PuppiMHT140 = cms.Path(l1tPuppiMHT140)
algorithms.append(cms.PSet(expression = cms.string("L1T_PuppiMHT140")))

l1tPuppiMET200 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2EtSum"),
    minPt = cms.double(93)
)
L1T_PuppiMET200 = cms.Path(l1tPuppiMET200)
algorithms.append(cms.PSet(expression = cms.string("L1T_PuppiMET200")))

l1tQuadJet70554040 = l1tGTQuadObjectCond.clone(
    collection1 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(38,30)
    ),
    collection2 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(27,25.0)
    ),
    collection3 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(25.0,25.0)
    ),
    collection4 = cms.PSet(
        tag = cms.InputTag("l1tGTProducer", "CL2JetsSC4"),
        minEta = cms.double(-2.4),
        maxEta = cms.double(2.4),
        regionsAbsEtaLowerBounds=cms.vdouble(0,1.5),
        regionsMinPt=cms.vdouble(25.0,25.0)
    ),

)
L1T_QuadJet70_55_40_40 = cms.Path(l1tQuadJet70554040)

l1tPuppiHT400 = l1tGTSingleObjectCond.clone(
    tag = cms.InputTag("l1tGTProducer", "CL2HtSum"),
    minScalarSumPt = cms.double(325) 
)
L1T_PuppiHT400 = cms.Path(l1tPuppiHT400)


algorithms.append(cms.PSet(name=cms.string("L1T_PuppiHT400_QuadJet70_55_40_40"),
                       expression=cms.string("L1T_PuppiHT400 and L1T_QuadJet70_55_40_40")))

