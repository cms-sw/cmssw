import FWCore.ParameterSet.Config as cms

from Validation.HGCalValidation.hgcalValidator_cfi import hgcalValidator as _hgcalValidator
from Validation.HGCalValidation.HLT_TICLIterLabels_cff import hltTiclIterLabelsPSet as _hltTiclIterLabelsPSet

hltAssociatorInstances = []
for labelts in _hltTiclIterLabelsPSet.labels:
    for labelsts in ['hltTiclSimTracksters', 'hltTiclSimTrackstersfromCPs']:
        hltAssociatorInstances.append(labelts+'To'+labelsts)
        hltAssociatorInstances.append(labelsts+'To'+labelts)

# Default is TICLv5
hltHgcalValidator = _hgcalValidator.clone(
    ticlGeom = cms.ESInputTag('', 'hlt'),
    LayerClustersInputMask = cms.VInputTag("hltTiclTrackstersCLUE3DHigh", "hltTiclSimTracksters:fromCPs", "hltTiclSimTracksters"),
    label_tst = cms.VInputTag(*[cms.InputTag(label) for label in _hltTiclIterLabelsPSet.labels] + [cms.InputTag("hltTiclSimTracksters", "fromCPs"), cms.InputTag("hltTiclSimTracksters")]),
    allTracksterTracksterAssociatorsLabels = cms.VInputTag( *[cms.InputTag('hltAllTrackstersToSimTrackstersAssociationsByLCs:'+associator) for associator in hltAssociatorInstances] ),
    allTracksterTracksterByHitsAssociatorsLabels = cms.VInputTag( *[cms.InputTag('hltAllTrackstersToSimTrackstersAssociationsByHits:'+associator) for associator in hltAssociatorInstances] ),
    associator = cms.untracked.InputTag("hltHGCalLayerClusterCaloParticleAssociation"),
    associatorSim = cms.untracked.InputTag("hltHGCalLayerClusterSimClusterAssociation"),
    dirName = cms.string('HLT/HGCAL/HGCalValidator/'),
    hits = cms.InputTag("hltHGCalRecHitMapProducer", "RefProdVectorHGCRecHitCollection"),
    hitMap = cms.InputTag("hltHGCalRecHitMapProducer","hgcalRecHitMap"),
    simTrackstersMap = cms.InputTag("hltTiclSimTracksters"),
    label_layerClustersPlots = cms.string("hltHgcalMergeLayerClusters"),
    label_lcl = cms.InputTag("hltMergeLayerClusters"),
    label_simTS = cms.InputTag("hltTiclSimTracksters"),
    label_simTSFromCP = cms.InputTag("hltTiclSimTracksters","fromCPs"),
    recoTracks = cms.InputTag("hltGeneralTracks"),
    simClustersToCaloParticlesMap = cms.InputTag("SimClusterToCaloParticleAssociation","simClusterToCaloParticleMap"),
    simTiclCandidates = cms.InputTag("hltTiclSimTracksters"),
    ticlCandidates = cms.string('hltTiclCandidate'),
    ticlTrackstersMerge = cms.InputTag("hltTiclCandidate"),
    mergeRecoToSimAssociator = cms.InputTag("hltAllTrackstersToSimTrackstersAssociationsByLCs","hltTiclCandidateTohltTiclSimTrackstersfromCPs"),
    mergeSimToRecoAssociator = cms.InputTag("hltAllTrackstersToSimTrackstersAssociationsByLCs","hltTiclSimTrackstersfromCPsTohltTiclCandidate"),
    label_cp_effic = cms.InputTag("mix", "MergedCaloTruth"),
    label_cp_fake = cms.InputTag("mix", "MergedCaloTruth"),
    label_scl = cms.InputTag("mix", "MergedCaloTruth")
)

from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
premix_stage2.toModify(hltHgcalValidator,
    label_cp_effic = cms.InputTag("mixData", "MergedCaloTruth"),
    label_cp_fake = cms.InputTag("mixData", "MergedCaloTruth"),
    label_scl = cms.InputTag("mixData", "MergedCaloTruth")
)

from Validation.HGCalValidation.ticlPFValidationDefault_cfi import ticlPFValidationDefault as _ticlPFValidationDefault
hltTICLPFValidation = _ticlPFValidationDefault.clone(
    folder = cms.string('HLT/HGCAL/'),
    ticlPFCandidates = cms.InputTag('hltPfTICL')
)

hltLayerClusterTesterECAL = cms.EDProducer("CaloClusterTester",
    PFCand = cms.InputTag("hltParticleFlowTmp"),
    Rechit = cms.InputTag("hltParticleFlowRecHitECALUnseeded"),
    RecoCluster = cms.InputTag("hltBarrelLayerClustersEB"),
    SimCluster = cms.InputTag("mix", "MergedCaloTruth"),
    CaloParticle = cms.InputTag("mix", "MergedCaloTruth"),
    ClusterSimClusterAssociator = cms.InputTag("hltBarrelLayerClusterSimClusterAssociationProducer"),
    ClusterCaloParticleAssociator = cms.InputTag("hltBarrelLayerClusterCaloParticleAssociationProducer"),
    outFolder = cms.string('HLT/TiclBarrel'),
    assocScoreThresholds = cms.vdouble(1., 0.5, 0.1),
    doMatchByScore = cms.bool(True),
    enFracCut = cms.double(0.),
    ptCut = cms.double(0.),
    etaCut = cms.double(1.48)
)
from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
premix_stage2.toModify(hltLayerClusterTesterECAL,
    SimCluster = cms.InputTag("mixData", "MergedCaloTruth"),
    CaloParticle = cms.InputTag("mixData", "MergedCaloTruth"),
)

hltLayerClusterTesterECALWithCut = hltLayerClusterTesterECAL.clone(
    enFracCut =  cms.double(0.01),
    ptCut = cms.double(0.1)
)

# SimToReco match based on shared energy fraction
hltLayerClusterTesterECALShEnF = hltLayerClusterTesterECAL.clone(
    doMatchByScore = cms.bool(False)
)

hltLayerClusterTesterECALShEnFWithCut = hltLayerClusterTesterECALShEnF.clone(
    enFracCut =  cms.double(0.01),
    ptCut = cms.double(0.1)
)


hltHgcalValSeq = cms.Sequence(
    hltHgcalValidator)

hltHgcalAndBarrelValSeq = cms.Sequence(
    hltHgcalValidator
    +hltLayerClusterTesterECALWithCut
    +hltLayerClusterTesterECALShEnFWithCut
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(hltHgcalValSeq, hltHgcalAndBarrelValSeq)
