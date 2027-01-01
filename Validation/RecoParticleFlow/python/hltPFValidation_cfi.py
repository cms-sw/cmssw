import FWCore.ParameterSet.Config as cms

_filter_sim_hits = cms.vstring("Ecal",)

_calo_truth = cms.InputTag("mix", "MergedCaloTruth")
_calo_truth_premix = cms.InputTag("mixData", "MergedCaloTruth")

# TICL geometry for the barrel associators; ECAL includes EE in Run-3, plus HGCal in Phase-2
hltPFValTiclGeomESProducer = cms.ESProducer('TICLGeomESProducer@alpaka',
    detectors = cms.vstring('ECAL', 'HCAL'),
    appendToDataLabel = cms.string('hltPFVal'),
)
from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toModify(hltPFValTiclGeomESProducer, detectors = ['ECAL', 'HCAL', 'HGCal'])
# @alpaka: only reaches processes that schedule the validation sequence
_hltPFValTiclGeomTask = cms.Task(hltPFValTiclGeomESProducer)

# Run-3: own PF rechit map, as hltprevalidation (hltRecHitMapProducer) is not scheduled
from RecoLocalCalo.HGCalRecProducers.recHitMapProducer_cfi import recHitMapProducer as _recHitMapProducer
hltPFValRecHitMapProducer = _recHitMapProducer.clone(
    hits = ["hltParticleFlowRecHitECALUnseeded", "hltParticleFlowRecHitHBHE"],
    doHgcalHits = False,
    doPFHits = True,
)
_hltPFValRun3Task = cms.Task(hltPFValTiclGeomESProducer, hltPFValRecHitMapProducer)
(~phase2_common).toReplaceWith(_hltPFValTiclGeomTask, _hltPFValRun3Task)

hltPFScAssocByEnergyScoreProducer = cms.EDProducer("BarrelPCToSCAssociatorByEnergyScoreProducer",
    hardScatterOnly = cms.bool(True),
    hitMapTag = cms.InputTag("hltRecHitMapProducer:pfRecHitMap"),
    hits = cms.InputTag("hltRecHitMapProducer", "RefProdVectorPFRecHitCollection"),
    ticlGeom = cms.ESInputTag("", "hltPFVal"),
)
(~phase2_common).toModify(hltPFScAssocByEnergyScoreProducer,
    hitMapTag = cms.InputTag("hltPFValRecHitMapProducer", "pfRecHitMap"),
    hits = cms.InputTag("hltPFValRecHitMapProducer", "RefProdVectorPFRecHitCollection"),
)

hltPFClusterSimClusterAssociationProducerECAL = cms.EDProducer("PCToSCAssociatorEDProducer",
    associator = cms.InputTag("hltPFScAssocByEnergyScoreProducer"),
    label_lcl = cms.InputTag("hltParticleFlowClusterECALUnseeded"),
    label_scl = _calo_truth,
    filter_sim_hits = _filter_sim_hits
)
from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
premix_stage2.toModify(hltPFClusterSimClusterAssociationProducerECAL,
    label_scl = _calo_truth_premix,
)

hltPFCpAssocByEnergyScoreProducer = cms.EDProducer("BarrelPCToCPAssociatorByEnergyScoreProducer",
    hardScatterOnly = cms.bool(True),
    hitMapTag = cms.InputTag("hltRecHitMapProducer:pfRecHitMap"),
    hits = cms.InputTag("hltRecHitMapProducer", "RefProdVectorPFRecHitCollection"),
    ticlGeom = cms.ESInputTag("", "hltPFVal"),
)
(~phase2_common).toModify(hltPFCpAssocByEnergyScoreProducer,
    hitMapTag = cms.InputTag("hltPFValRecHitMapProducer", "pfRecHitMap"),
    hits = cms.InputTag("hltPFValRecHitMapProducer", "RefProdVectorPFRecHitCollection"),
)

hltPFClusterCaloParticleAssociationProducerECAL = cms.EDProducer("PCToCPAssociatorEDProducer",
    associator = cms.InputTag("hltPFCpAssocByEnergyScoreProducer"),
    label_lc = cms.InputTag("hltParticleFlowClusterECALUnseeded"),
    label_cp = _calo_truth,
    filter_sim_hits = _filter_sim_hits
)
premix_stage2.toModify(hltPFClusterCaloParticleAssociationProducerECAL,
    label_cp = _calo_truth_premix,
)

hltPFClusterTesterECAL = cms.EDProducer("PFClusterTester",
    PFCand = cms.InputTag("hltParticleFlow"),
    Rechit = cms.InputTag("hltParticleFlowRecHitECALUnseeded"),
    RecoCluster = cms.InputTag("hltParticleFlowClusterECALUnseeded"),
    SimCluster = _calo_truth,
    CaloParticle = _calo_truth,
    ClusterSimClusterAssociator = cms.InputTag("hltPFClusterSimClusterAssociationProducerECAL"),
    ClusterCaloParticleAssociator = cms.InputTag("hltPFClusterCaloParticleAssociationProducerECAL"),
    filter_sim_hits = _filter_sim_hits,
    outFolder = cms.string('HLT/ParticleFlow'),
    assocScoreThresholds = cms.vdouble(0.1, 0.4, 0.7),
    doMatchByScore = cms.bool(True),
    enFracCut = cms.double(0.),
    ptCut = cms.double(0.),
    etaCut = cms.double(3.0),
    responseMax = cms.double(3.0),
    responseBins = cms.uint32(150),
)
phase2_common.toModify(hltPFClusterTesterECAL, PFCand = cms.InputTag("hltParticleFlowTmp"), etaCut = cms.double(1.48))
premix_stage2.toModify(hltPFClusterTesterECAL,
    SimCluster = _calo_truth_premix,
    CaloParticle = _calo_truth_premix,
)

hltDigisTesterECAL = cms.EDProducer("DigisTester",
    ecalEBDigis = cms.InputTag("hltEcalDigis", "ebDigis"),
    ecalEEDigis = cms.InputTag("hltEcalDigis", "eeDigis"),
    outFolder = cms.string('HLT/ParticleFlow'),
)

hltRecHitTesterECAL = cms.EDProducer("RecHitTester",
    outFolder = cms.string('HLT/ParticleFlow'),
    ebSimHits = cms.InputTag('g4SimHits', 'EcalHitsEB'),
    eeSimHits = cms.InputTag('g4SimHits', 'EcalHitsEE'),
    ebRecHits = cms.InputTag('hltEcalRecHit', 'EcalRecHitsEB'),
    eeRecHits = cms.InputTag('hltEcalRecHit', 'EcalRecHitsEE'),
    ebUncalibRecHits = cms.InputTag('hltEcalUncalibRecHit', 'EcalUncalibRecHitsEB'),
    eeUncalibRecHits = cms.InputTag('hltEcalUncalibRecHit', 'EcalUncalibRecHitsEE'),
    pfRecHits = cms.InputTag('hltParticleFlowRecHitECALUnseeded'),
)
phase2_common.toModify(hltRecHitTesterECAL,
                       eeSimHits = cms.InputTag('g4SimHits', 'HGCHitsEE'),
                       ebUncalibRecHits = cms.InputTag('hltEcalMultiFitUncalibRecHit', 'EcalUncalibRecHitsEB'),
                       eeUncalibRecHits = cms.InputTag('hltEcalMultiFitUncalibRecHit', 'EcalUncalibRecHitsEE')
                       )

hltPFClusterTesterECALWithCut = hltPFClusterTesterECAL.clone(
    enFracCut = cms.double(0.01),
    ptCut = cms.double(0.1)
)

# SimToReco match based on shared energy fraction
hltPFClusterTesterECALShEnF = hltPFClusterTesterECAL.clone(
    doMatchByScore = cms.bool(False)
)

hltPFClusterTesterECALShEnFWithCut = hltPFClusterTesterECALShEnF.clone(
    enFracCut = cms.double(0.01),
    ptCut = cms.double(0.1)
)

# MC-truth-graph (caloBoundary) validation of the ECAL PF clusters
from SimGeneral.TruthGraphAssociatorProducers.truthGraphAssociators_cff import truthBranchTargets as _truthBranchTargets
from SimGeneral.TruthGraphAssociatorProducers.truthGraphAssociators_cff import truthBranchPFClusterEcalAssociators as _truthBranchPFClusterEcalAssociators
from SimGeneral.TruthGraphAssociatorProducers.truthCaloBoundaryAssociators_cff import truthBranchTargetsCaloBoundary as _truthBranchTargetsCaloBoundary

_pf_cluster = "hltParticleFlowClusterECALUnseeded"
_pf_rechit = "hltParticleFlowRecHitECALUnseeded"
_cb_targets = cms.InputTag("hltPFTruthTargetsCaloBoundary", "truthToRecoTargetsCaloBoundary")

# denominator: caloBoundary objects (no pt floor, pileup included)
hltPFTruthTargetsCaloBoundary = _truthBranchTargetsCaloBoundary.clone()
# default candidate roots, used to classify split clusters
hltPFTruthTargetsAll = _truthBranchTargets.clone()

hltPFTruthAssociatorCaloBoundary = _truthBranchPFClusterEcalAssociators.clone(
    recoCollections = cms.VInputTag(_pf_cluster),
    pfRecHits = cms.VInputTag(_pf_rechit),
    targetsSrc = _cb_targets,
    assignableTargetsSrc = _cb_targets,
    skipMissingInputs = cms.bool(True),
)
hltPFTruthAssociatorAll = _truthBranchPFClusterEcalAssociators.clone(
    recoCollections = cms.VInputTag(_pf_cluster),
    pfRecHits = cms.VInputTag(_pf_rechit),
    targetsSrc = cms.InputTag("hltPFTruthTargetsAll", "selectedRoots"),
    assignableTargetsSrc = cms.InputTag("hltPFTruthTargetsAll", "assignableRoots"),
    skipMissingInputs = cms.bool(True),
)

hltPFClusterTruthGraphTesterECAL = cms.EDProducer("PFClusterTruthGraphTester",
    Rechit = cms.InputTag(_pf_rechit),
    RecoCluster = cms.InputTag(_pf_cluster),
    TruthGraph = cms.InputTag("truthLogicalGraphProducer"),
    HitIndex = cms.InputTag("truthLogicalGraphHitIndexProducer"),
    TruthTargets = _cb_targets,
    TruthEligibility = cms.InputTag("hltPFTruthTargetsCaloBoundary", "truthToRecoTargetsCaloBoundaryEligibility"),
    TruthToRecoMap = cms.InputTag("hltPFTruthAssociatorCaloBoundary", _pf_cluster + "TruthToReco"),
    RecoToTruthMap = cms.InputTag("hltPFTruthAssociatorCaloBoundary", _pf_cluster + "RecoToTruthFixed"),
    RecoToTruthAllMap = cms.InputTag("hltPFTruthAssociatorAll", _pf_cluster + "RecoToTruthFixed"),
    outFolder = cms.string('HLT/ParticleFlow'),
    assocScoreThresholds = hltPFClusterTesterECAL.assocScoreThresholds,
    doMatchByScore = cms.bool(True),
    requireZeroEligibility = cms.bool(True),
    ptCut = cms.double(0.1),
    etaCut = cms.double(1.479),
    recoEnergyCut = cms.double(1.0),
    responseMax = cms.double(3.0),
    responseBins = cms.uint32(150),
)

# truth-to-reco match based on shared energy fraction
hltPFClusterTruthGraphTesterECALShEnF = hltPFClusterTruthGraphTesterECAL.clone(
    doMatchByScore = cms.bool(False)
)

# modules are listed explicitly: a private Sequence cannot be nested in a process sequence
PFValSeq = cms.Sequence(
    hltPFScAssocByEnergyScoreProducer
    +hltPFClusterSimClusterAssociationProducerECAL
    +hltPFCpAssocByEnergyScoreProducer
    +hltPFClusterCaloParticleAssociationProducerECAL
    +hltPFClusterTesterECALWithCut
    +hltDigisTesterECAL
    +hltRecHitTesterECAL,
    _hltPFValTiclGeomTask
)

# Phase-2 with the truth graph: truth-graph cluster testers replace the legacy ones
# (the truth graph is not built under premix_stage2)
from Configuration.ProcessModifiers.enableTruth_cff import enableTruth
from Configuration.Eras.Modifier_phase2_hgcal_cff import phase2_hgcal
(enableTruth & phase2_hgcal & ~premix_stage2).toReplaceWith(PFValSeq, cms.Sequence(
    hltPFTruthTargetsCaloBoundary
    +hltPFTruthTargetsAll
    +hltPFTruthAssociatorCaloBoundary
    +hltPFTruthAssociatorAll
    +hltPFClusterTruthGraphTesterECAL
    +hltDigisTesterECAL
    +hltRecHitTesterECAL
))

def addLegacyPFClusterTesters(process):
    """Also run the legacy cluster testers in a Phase-2 truth-graph job (side-by-side comparison)."""
    process.hltPFLegacyClusterValSeq = cms.Sequence(
        process.hltPFScAssocByEnergyScoreProducer
        +process.hltPFClusterSimClusterAssociationProducerECAL
        +process.hltPFCpAssocByEnergyScoreProducer
        +process.hltPFClusterCaloParticleAssociationProducerECAL
        +process.hltPFClusterTesterECALWithCut,
        cms.Task(process.hltPFValTiclGeomESProducer)
    )
    # legacy testers need EB sim hits in the calo truth (if mixing runs in this job)
    if hasattr(process, 'mix') and hasattr(process.mix.digitizers, 'calotruth'):
        _hits = process.mix.digitizers.calotruth.simHitCollections
        _eb = cms.InputTag('g4SimHits', 'EcalHitsEB')
        if not hasattr(_hits, 'ecal'):
            _hits.ecal = cms.VInputTag()
        if _eb not in _hits.ecal:
            _hits.ecal.append(_eb)
    process.hltPFLegacyClusterValidation_step = cms.EndPath(process.hltPFLegacyClusterValSeq)
    if process.schedule_() is not None:
        process.schedule.append(process.hltPFLegacyClusterValidation_step)
    return process

def addShEnFPFClusterTesters(process):
    """Opt-in: add the shared-energy-fraction (ShEnF) cluster testers; in a harvesting job, harvest their folders."""
    from Validation.RecoParticleFlow.hltPFPostProcessor_cfi import addShEnFPostProcessing
    for name, truth in (('hltPFClusterPostProcessor', False), ('hltPFClusterTruthGraphPostProcessor', True)):
        if hasattr(process, name):
            addShEnFPostProcessing(getattr(process, name), truth)
    modules = []
    if hasattr(process, 'PFValSeq') and 'hltPFClusterTruthGraphTesterECAL' in process.PFValSeq.moduleNames():
        modules.append(process.hltPFClusterTruthGraphTesterECALShEnF)
    elif hasattr(process, 'hltPFClusterTesterECALShEnFWithCut') and hasattr(process, 'PFValSeq'):
        modules.append(process.hltPFClusterTesterECALShEnFWithCut)
    if hasattr(process, 'hltPFLegacyClusterValSeq') and process.hltPFClusterTesterECALShEnFWithCut not in modules:
        modules.append(process.hltPFClusterTesterECALShEnFWithCut)
    if not modules:
        return process
    task = cms.Task(process.hltPFValTiclGeomESProducer)
    if hasattr(process, 'hltPFValRecHitMapProducer'):
        task.add(process.hltPFValRecHitMapProducer)
    process.hltPFShEnFValSeq = cms.Sequence(sum(modules[1:], modules[0]), task)
    process.hltPFShEnFValidation_step = cms.EndPath(process.hltPFShEnFValSeq)
    if process.schedule_() is not None:
        process.schedule.append(process.hltPFShEnFValidation_step)
    return process
