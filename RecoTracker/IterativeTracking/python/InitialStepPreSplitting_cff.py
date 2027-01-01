import FWCore.ParameterSet.Config as cms
from Configuration.Eras.Modifier_tracker_apv_vfp30_2016_cff import tracker_apv_vfp30_2016 as _tracker_apv_vfp30_2016

### STEP 0 ###

# hit building
from RecoLocalTracker.SiPixelRecHits.PixelCPEESProducers_cff import *
from RecoTracker.TransientTrackingRecHit.TTRHBuilders_cff import *

from RecoTracker.TkSeedGenerator.trackerClusterCheck_cfi import trackerClusterCheck as _trackerClusterCheck
trackerClusterCheckPreSplitting = _trackerClusterCheck.clone(
    PixelClusterCollectionLabel = 'siPixelClustersPreSplitting'
)

# SEEDING LAYERS
import RecoTracker.TkSeedingLayers.PixelLayerTriplets_cfi
import RecoTracker.TkSeedingLayers.PixelLayerQuadruplets_cfi
initialStepSeedLayersPreSplitting = RecoTracker.TkSeedingLayers.PixelLayerTriplets_cfi.PixelLayerTriplets.clone(
    FPix = dict(HitProducer = 'siPixelRecHitsPreSplitting'),
    BPix = dict(HitProducer = 'siPixelRecHitsPreSplitting')
)
from Configuration.Eras.Modifier_trackingPhase1_cff import trackingPhase1
trackingPhase1.toModify(initialStepSeedLayersPreSplitting,
    layerList = RecoTracker.TkSeedingLayers.PixelLayerQuadruplets_cfi.PixelLayerQuadruplets.layerList.value()
)
from Configuration.ProcessModifiers.splitClustersInPhase2Pixel_cff import splitClustersInPhase2Pixel
splitClustersInPhase2Pixel.toModify(initialStepSeedLayersPreSplitting,
    layerList = ['BPix1+BPix2+BPix3+BPix4',
                 'BPix1+BPix2+BPix3+FPix1_pos','BPix1+BPix2+BPix3+FPix1_neg',
                 'BPix1+BPix2+FPix1_pos+FPix2_pos', 'BPix1+BPix2+FPix1_neg+FPix2_neg',
                 'BPix1+FPix1_pos+FPix2_pos+FPix3_pos','BPix1+FPix1_neg+FPix2_neg+FPix3_neg']
)

# TrackingRegion
from RecoTracker.TkTrackingRegions.globalTrackingRegionFromBeamSpot_cfi import globalTrackingRegionFromBeamSpot as _globalTrackingRegionFromBeamSpot
initialStepTrackingRegionsPreSplitting = _globalTrackingRegionFromBeamSpot.clone(RegionPSet = dict(
    ptMin        = 0.6,
    originRadius = 0.02,
    nSigmaZ      = 4.0
))
trackingPhase1.toModify(initialStepTrackingRegionsPreSplitting, RegionPSet = dict(ptMin = 0.5))
splitClustersInPhase2Pixel.toModify(initialStepTrackingRegionsPreSplitting, RegionPSet = dict(ptMin = 3.2,originRadius = 0.03))

# seeding
from RecoTracker.TkHitPairs.hitPairEDProducer_cfi import hitPairEDProducer as _hitPairEDProducer
initialStepHitDoubletsPreSplitting = _hitPairEDProducer.clone(
    seedingLayers   = 'initialStepSeedLayersPreSplitting',
    trackingRegions = 'initialStepTrackingRegionsPreSplitting',
    clusterCheck    = 'trackerClusterCheckPreSplitting',
    maxElement      = 50000000,
    produceIntermediateHitDoublets = True,
)
from RecoTracker.PixelSeeding.pixelTripletHLTEDProducer_cfi import pixelTripletHLTEDProducer as _pixelTripletHLTEDProducer
from RecoTracker.PixelLowPtUtilities.ClusterShapeHitFilterESProducer_cfi import *
import RecoTracker.PixelLowPtUtilities.LowPtClusterShapeSeedComparitor_cfi
initialStepHitTripletsPreSplitting = _pixelTripletHLTEDProducer.clone(
    doublets              = 'initialStepHitDoubletsPreSplitting',
    produceSeedingHitSets = True,
    SeedComparitorPSet = RecoTracker.PixelLowPtUtilities.LowPtClusterShapeSeedComparitor_cfi.LowPtClusterShapeSeedComparitor.clone(
        clusterShapeCacheSrc = 'siPixelClusterShapeCachePreSplitting'
    ),
)
from RecoTracker.PixelSeeding.caHitQuadrupletEDProducer_cfi import caHitQuadrupletEDProducer as _caHitQuadrupletEDProducer
trackingPhase1.toModify(initialStepHitDoubletsPreSplitting, layerPairs = [0,1,2]) # layer pairs (0,1), (1,2), (2,3)
splitClustersInPhase2Pixel.toModify(initialStepHitDoubletsPreSplitting, layerPairs = [0,1,2]) # layer pairs (0,1), (1,2), (2,3)
initialStepHitQuadrupletsPreSplitting = _caHitQuadrupletEDProducer.clone(
    doublets = 'initialStepHitDoubletsPreSplitting',
    extraHitRPhitolerance = initialStepHitTripletsPreSplitting.extraHitRPhitolerance,
    SeedComparitorPSet = initialStepHitTripletsPreSplitting.SeedComparitorPSet,
    maxChi2 = dict(
        pt1    = 0.7, pt2    = 2,
        value1 = 200, value2 = 50,
    ),
    useBendingCorrection = True,
    fitFastCircle        = True,
    fitFastCircleChi2Cut = True,
    CAThetaCut           = 0.0012,
    CAPhiCut             = 0.2,
)
splitClustersInPhase2Pixel.toModify(initialStepHitQuadrupletsPreSplitting,
    CAThetaCut = 0.0010,
    CAPhiCut   = 0.175,
)
from RecoTracker.TkSeedGenerator.seedCreatorFromRegionConsecutiveHitsEDProducer_cff import seedCreatorFromRegionConsecutiveHitsEDProducer as _seedCreatorFromRegionConsecutiveHitsEDProducer
initialStepSeedsPreSplitting = _seedCreatorFromRegionConsecutiveHitsEDProducer.clone(
    seedingHitSets = 'initialStepHitTripletsPreSplitting',
)
trackingPhase1.toModify(initialStepSeedsPreSplitting, seedingHitSets = 'initialStepHitQuadrupletsPreSplitting')
splitClustersInPhase2Pixel.toModify(initialStepSeedsPreSplitting, seedingHitSets = 'initialStepHitQuadrupletsPreSplitting')


# building
import TrackingTools.TrajectoryFiltering.TrajectoryFilter_cff
_initialStepTrajectoryFilterBasePreSplitting = TrackingTools.TrajectoryFiltering.TrajectoryFilter_cff.CkfBaseTrajectoryFilter_block.clone(
    minimumNumberOfHits = 4,
    minPt               = 0.2,
)
initialStepTrajectoryFilterBasePreSplitting = _initialStepTrajectoryFilterBasePreSplitting.clone(
    maxCCCLostHits      = 0,
    minGoodStripCharge  = cms.PSet(refToPSet_ = cms.string('SiStripClusterChargeCutLoose'))
)
splitClustersInPhase2Pixel.toReplaceWith(initialStepTrajectoryFilterBasePreSplitting, _initialStepTrajectoryFilterBasePreSplitting)
from Configuration.Eras.Modifier_tracker_apv_vfp30_2016_cff import tracker_apv_vfp30_2016
_tracker_apv_vfp30_2016.toModify(initialStepTrajectoryFilterBasePreSplitting, maxCCCLostHits = 2)
import RecoTracker.PixelLowPtUtilities.StripSubClusterShapeTrajectoryFilter_cfi
initialStepTrajectoryFilterShapePreSplitting = RecoTracker.PixelLowPtUtilities.StripSubClusterShapeTrajectoryFilter_cfi.StripSubClusterShapeTrajectoryFilterTIX12.clone()
initialStepTrajectoryFilterPreSplitting = cms.PSet(
    ComponentType = cms.string('CompositeTrajectoryFilter'),
    filters = cms.VPSet(
        cms.PSet( refToPSet_ = cms.string('initialStepTrajectoryFilterBasePreSplitting')),
        cms.PSet( refToPSet_ = cms.string('initialStepTrajectoryFilterShapePreSplitting'))),
)
splitClustersInPhase2Pixel.toReplaceWith(initialStepTrajectoryFilterPreSplitting, TrackingTools.TrajectoryFiltering.TrajectoryFilter_cff.CkfBaseTrajectoryFilter_block.clone(
    minimumNumberOfHits = 3,
    minPt               = 0.2
))

import RecoTracker.MeasurementDet.Chi2ChargeMeasurementEstimator_cfi
initialStepChi2EstPreSplitting = RecoTracker.MeasurementDet.Chi2ChargeMeasurementEstimator_cfi.Chi2ChargeMeasurementEstimator.clone(
    ComponentName = 'initialStepChi2EstPreSplitting',
    nSigma        = 3.0,
    MaxChi2       = 16.0,
    clusterChargeCut = cms.PSet(refToPSet_ = cms.string('SiStripClusterChargeCutLoose')),
)
_tracker_apv_vfp30_2016.toModify(initialStepChi2EstPreSplitting,
    clusterChargeCut = dict(refToPSet_ = 'SiStripClusterChargeCutTiny')
)
splitClustersInPhase2Pixel.toModify(initialStepChi2EstPreSplitting,
    clusterChargeCut = dict(refToPSet_ = 'SiStripClusterChargeCutNone'),
)

import RecoTracker.CkfPattern.GroupedCkfTrajectoryBuilder_cfi
initialStepTrajectoryBuilderPreSplitting = RecoTracker.CkfPattern.GroupedCkfTrajectoryBuilder_cfi.GroupedCkfTrajectoryBuilderIterativeDefault.clone(
    trajectoryFilter = dict(refToPSet_ = 'initialStepTrajectoryFilterPreSplitting'),
    alwaysUseInvalidHits = True,
    maxCand   = 3,
    estimator = 'initialStepChi2Est',
)

import RecoTracker.CkfPattern.CkfTrackCandidates_cfi
initialStepTrackCandidatesPreSplitting = RecoTracker.CkfPattern.CkfTrackCandidates_cfi.ckfTrackCandidatesIterativeDefault.clone(
    src = 'initialStepSeedsPreSplitting',
    ### these two parameters are relevant only for the CachingSeedCleanerBySharedInput
    numHitsForSeedCleaner = 50,
    onlyPixelHitsForSeedCleaner = True,
    TrajectoryBuilderPSet = dict(refToPSet_ = 'initialStepTrajectoryBuilderPreSplitting'),
    doSeedingRegionRebuilding = True,
    useHitsSplitting = True,
    MeasurementTrackerEvent = 'MeasurementTrackerEventPreSplitting',
)

from Configuration.ProcessModifiers.trackingMkFitInitialStepPreSplitting_cff import trackingMkFitInitialStepPreSplitting
from RecoTracker.MkFit.mkFitGeometryESProducer_cfi import mkFitGeometryESProducer
import RecoTracker.MkFit.mkFitSiPixelHitConverter_cfi as _mkFitSiPixelHitConverter_cfi
import RecoTracker.MkFit.mkFitSiStripHitConverter_cfi as _mkFitSiStripHitConverter_cfi
import RecoTracker.MkFit.mkFitEventOfHitsProducer_cfi as _mkFitEventOfHitsProducer_cfi
import RecoTracker.MkFit.mkFitSeedConverter_cfi as _mkFitSeedConverter_cfi
import RecoTracker.MkFit.mkFitIterationConfigESProducer_cfi as _mkFitIterationConfigESProducer_cfi
import RecoTracker.MkFit.mkFitProducer_cfi as _mkFitProducer_cfi
import RecoTracker.MkFit.mkFitOutputConverter_cfi as _mkFitOutputConverter_cfi
mkFitSiPixelHitsPreSplitting = _mkFitSiPixelHitConverter_cfi.mkFitSiPixelHitConverter.clone(
    hits = 'siPixelRecHitsPreSplitting',
    clusters = 'siPixelClustersPreSplitting'
)
mkFitSiStripHits = _mkFitSiStripHitConverter_cfi.mkFitSiStripHitConverter.clone() # TODO: figure out better place for this module?
mkFitEventOfHitsPreSplitting = _mkFitEventOfHitsProducer_cfi.mkFitEventOfHitsProducer.clone(
    pixelHits = 'mkFitSiPixelHitsPreSplitting'
)
initialStepTrackCandidatesMkFitSeedsPreSplitting = _mkFitSeedConverter_cfi.mkFitSeedConverter.clone(
    seeds = 'initialStepSeedsPreSplitting',
)
# TODO: or try to re-use the ESProducer of initialStep?
initialStepTrackCandidatesMkFitConfigPreSplitting = _mkFitIterationConfigESProducer_cfi.mkFitIterationConfigESProducer.clone(
    ComponentName = 'initialStepTrackCandidatesMkFitConfigPreSplitting',
    config = 'RecoTracker/MkFit/data/mkfit-phase1-initialStep.json',
)
initialStepTrackCandidatesMkFitPreSplitting = _mkFitProducer_cfi.mkFitProducer.clone(
    pixelHits = 'mkFitSiPixelHitsPreSplitting',
    eventOfHits = 'mkFitEventOfHitsPreSplitting',
    seeds = 'initialStepTrackCandidatesMkFitSeedsPreSplitting',
    config = ('', 'initialStepTrackCandidatesMkFitConfigPreSplitting'),
)
trackingMkFitInitialStepPreSplitting.toReplaceWith(initialStepTrackCandidatesPreSplitting, _mkFitOutputConverter_cfi.mkFitOutputConverter.clone(
    mkFitPixelHits = 'mkFitSiPixelHitsPreSplitting',
    mkFitEventOfHits = 'mkFitEventOfHitsPreSplitting',
    seeds = 'initialStepSeedsPreSplitting',
    mkFitSeeds = 'initialStepTrackCandidatesMkFitSeedsPreSplitting',
    tracks = 'initialStepTrackCandidatesMkFitPreSplitting',
))

# fitting
import RecoTracker.TrackProducer.TrackProducerIterativeDefault_cfi
initialStepTracksPreSplitting = RecoTracker.TrackProducer.TrackProducerIterativeDefault_cfi.TrackProducerIterativeDefault.clone(
    src              = 'initialStepTrackCandidatesPreSplitting',
    AlgorithmName    = 'initialStep',
    Fitter           = 'FlexibleKFFittingSmoother',
    NavigationSchool = '',
    MeasurementTrackerEvent = ''
)
initialStepTracksPreSplitting.MeasurementTrackerEvent = 'MeasurementTrackerEventPreSplitting'

#vertices
from RecoVertex.PrimaryVertexProducer.OfflinePrimaryVertices_cfi import offlinePrimaryVertices as _offlinePrimaryVertices
firstStepPrimaryVerticesPreSplitting = _offlinePrimaryVertices.clone(
    TrackLabel = 'initialStepTracksPreSplitting',
    vertexCollections = [_offlinePrimaryVertices.vertexCollections[0].clone()]
)
from Configuration.Eras.Modifier_pp_on_XeXe_2017_cff import pp_on_XeXe_2017
from Configuration.ProcessModifiers.pp_on_AA_cff import pp_on_AA
(pp_on_XeXe_2017 | pp_on_AA).toModify(firstStepPrimaryVerticesPreSplitting, 
    TkFilterParameters = dict(
        trackQuality = 'any',
        maxNumTracksThreshold = 2**31-1
    ) 
)

#Jet Core emulation to identify jet-tracks
from RecoTracker.IterativeTracking.InitialStep_cff import initialStepTrackRefsForJets, caloTowerForTrk, ak4CaloJetsForTrk
from RecoTracker.IterativeTracking.JetCoreRegionalStep_cff import jetsForCoreTracking
initialStepTrackRefsForJetsPreSplitting = initialStepTrackRefsForJets.clone(
    src = 'initialStepTracksPreSplitting'
)
caloTowerForTrkPreSplitting = caloTowerForTrk.clone()
ak4CaloJetsForTrkPreSplitting = ak4CaloJetsForTrk.clone(
    src    = 'caloTowerForTrkPreSplitting',
    srcPVs = 'firstStepPrimaryVerticesPreSplitting'
)

from Configuration.ProcessModifiers.hltClusterSplitting_cff import hltClusterSplitting
hltClusterSplitting.toModify(ak4CaloJetsForTrkPreSplitting,
    srcPVs = 'hltPixelVertices'
)

jetsForCoreTrackingPreSplitting = jetsForCoreTracking.clone(
    src    = 'ak4CaloJetsForTrkPreSplitting'
)

#Cluster Splitting
from RecoLocalTracker.SubCollectionProducers.jetCoreClusterSplitter_cfi import jetCoreClusterSplitter
siPixelClusters = jetCoreClusterSplitter.clone(
    pixelClusters = 'siPixelClustersPreSplitting',
    vertices      = 'firstStepPrimaryVerticesPreSplitting',
    cores         = 'jetsForCoreTrackingPreSplitting'
)



# Final sequence
from RecoLocalTracker.SiPixelRecHits.SiPixelRecHits_cfi import siPixelRecHits
from RecoTracker.MeasurementDet.MeasurementTrackerEventProducer_cfi import MeasurementTrackerEvent
from RecoTracker.PixelLowPtUtilities.siPixelClusterShapeCache_cfi import *
InitialStepPreSplittingTask = cms.Task(trackerClusterCheckPreSplitting,
                                       initialStepSeedLayersPreSplitting,
                                       initialStepTrackingRegionsPreSplitting,
                                       initialStepHitDoubletsPreSplitting,
                                       initialStepHitTripletsPreSplitting,
                                       initialStepSeedsPreSplitting,
                                       initialStepTrackCandidatesPreSplitting,
                                       initialStepTracksPreSplitting,
                                       firstStepPrimaryVerticesPreSplitting,
                                       initialStepTrackRefsForJetsPreSplitting,
                                       caloTowerForTrkPreSplitting,
                                       ak4CaloJetsForTrkPreSplitting,
                                       jetsForCoreTrackingPreSplitting,
                                       siPixelClusters,
                                       siPixelRecHits,
                                       MeasurementTrackerEvent,
                                       siPixelClusterShapeCache)

hltClusterSplitting.toModify(siPixelClusters,
    vertices = cms.InputTag("hltPixelVertices") 
)

InitialStepPreSplittingFromHLTTask = cms.Task(
                                       caloTowerForTrkPreSplitting,
                                       ak4CaloJetsForTrkPreSplitting,
                                       jetsForCoreTrackingPreSplitting,
                                       siPixelClusters,
                                       siPixelRecHits,
                                       MeasurementTrackerEvent,
                                       siPixelClusterShapeCache)
hltClusterSplitting.toReplaceWith(InitialStepPreSplittingTask, InitialStepPreSplittingFromHLTTask)

InitialStepPreSplitting = cms.Sequence(InitialStepPreSplittingTask)
_InitialStepPreSplittingTask_trackingPhase1 = InitialStepPreSplittingTask.copy()
_InitialStepPreSplittingTask_trackingPhase1.replace(initialStepHitTripletsPreSplitting, cms.Task(initialStepHitTripletsPreSplitting,initialStepHitQuadrupletsPreSplitting))
trackingPhase1.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_trackingPhase1.copyAndExclude([initialStepHitTripletsPreSplitting]))
_InitialStepPreSplittingTask_trackingPhase2PU140 = InitialStepPreSplittingTask.copy()
_InitialStepPreSplittingTask_trackingPhase2PU140.replace(initialStepHitTripletsPreSplitting, cms.Task(initialStepHitTripletsPreSplitting,initialStepHitQuadrupletsPreSplitting))
splitClustersInPhase2Pixel.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_trackingPhase2PU140.copyAndExclude([initialStepHitTripletsPreSplitting]))

from Configuration.ProcessModifiers.trackingMkFitCommon_cff import trackingMkFitCommon
_InitialStepPreSplittingTask_trackingMkFitCommon = InitialStepPreSplittingTask.copy()
_InitialStepPreSplittingTask_trackingMkFitCommon.add(mkFitSiStripHits, mkFitGeometryESProducer)
trackingMkFitCommon.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_trackingMkFitCommon)
_InitialStepPreSplittingTask_trackingMkFit = InitialStepPreSplittingTask.copy()
_InitialStepPreSplittingTask_trackingMkFit.add(mkFitSiPixelHitsPreSplitting, mkFitEventOfHitsPreSplitting, initialStepTrackCandidatesMkFitSeedsPreSplitting, initialStepTrackCandidatesMkFitPreSplitting, initialStepTrackCandidatesMkFitConfigPreSplitting)
trackingMkFitInitialStepPreSplitting.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_trackingMkFit)

from Configuration.Eras.Modifier_trackingPhase2PU140_cff import trackingPhase2PU140
# Phase-2: mkFit pre-splitting initialStep uses the Phase-2 OT hits (no SiStrip) and the Phase-2 iteration config
from RecoTracker.IterativeTracking.InitialStep_cff import mkFitSiPhase2Hits
from RecoLocalTracker.Phase2TrackerRecHits.Phase2TrackerRecHits_cfi import siPhase2RecHits
_trackingMkFitInitialStepPreSplitting_Phase2 = trackingMkFitInitialStepPreSplitting & trackingPhase2PU140
_trackingMkFitInitialStepPreSplitting_Phase2.toModify(initialStepTrackCandidatesMkFitConfigPreSplitting,
    config = "RecoTracker/MkFit/data/mkfit-phase2-initialStep.json")
_trackingMkFitInitialStepPreSplitting_Phase2.toModify(mkFitEventOfHitsPreSplitting,
    stripHits = "mkFitSiPhase2Hits", useStripStripQualityDB = False)
_trackingMkFitInitialStepPreSplitting_Phase2.toModify(initialStepTrackCandidatesMkFitPreSplitting, stripHits = "mkFitSiPhase2Hits")
_trackingMkFitInitialStepPreSplitting_Phase2.toModify(initialStepTrackCandidatesPreSplitting, mkFitStripHits = "mkFitSiPhase2Hits")
_InitialStepPreSplittingTask_trackingMkFit_Phase2 = InitialStepPreSplittingTask.copyAndExclude([mkFitSiStripHits])
_InitialStepPreSplittingTask_trackingMkFit_Phase2.add(siPhase2RecHits, mkFitSiPhase2Hits)
_trackingMkFitInitialStepPreSplitting_Phase2.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_trackingMkFit_Phase2)


# Although InitialStepPreSplitting is not really part of LowPU/Run1/Phase2PU140
# tracking, we use it to get siPixelClusters and siPixelRecHits
# collections for non-splitted pixel clusters. All modules before
# iterTracking sequence use siPixelClustersPreSplitting and
# siPixelRecHitsPreSplitting for that purpose.
#
# If siPixelClusters would be defined in
# RecoLocalTracker.Configuration.RecoLocalTracker_cff, we would have a
# situation where
# - LowPU/Phase2PU140 has siPixelClusters defined in RecoLocalTracker_cff
# - everything else has siPixelClusters defined here
# and this leads to a mess. The way it is done here we have only
# one place (within Reconstruction_cff) where siPixelClusters
# module is defined.
from RecoLocalTracker.SiPixelClusterizer.SiPixelClusterizer_cfi import siPixelClusters as _siPixelClusters
from Configuration.Eras.Modifier_trackingLowPU_cff import trackingLowPU
trackingLowPU.toReplaceWith(siPixelClusters, _siPixelClusters)
from Configuration.Eras.Modifier_trackingPhase2PU140_cff import trackingPhase2PU140
(trackingPhase2PU140 & ~splitClustersInPhase2Pixel).toReplaceWith(siPixelClusters, _siPixelClusters)
_InitialStepPreSplittingTask_LowPU = cms.Task(
    siPixelClusters ,
    siPixelRecHits ,
    MeasurementTrackerEvent ,
    siPixelClusterShapeCache
)
trackingLowPU.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_LowPU)
(trackingPhase2PU140 & ~splitClustersInPhase2Pixel).toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_LowPU)
splitClustersInPhase2Pixel.toModify(siPixelClusters,
    centralMIPCharge  = cms.double(12000),
    expSizeXAtLorentzAngleIncidence = cms.double(1.5),
    expSizeXDeltaPerTanAlpha = cms.double(5.2),
    expSizeYAtNormalIncidence = cms.double(2.3),
    tanLorentzAngle = cms.double(-0.21),
    tanLorentzAngleBarrelLayer1 = cms.double(0.0),
    chargeFractionMin = cms.double(2.0),
    forceXError = cms.double(25.0),
    forceYError = cms.double(100.0),
)
##
## Modify for the tau embedding methods cleaning step
##
from Configuration.ProcessModifiers.tau_embedding_cleaning_cff import tau_embedding_cleaning
from TauAnalysis.MCEmbeddingTools.Cleaning_RECO_cff import tau_embedding_siPixelClusters_cleaner
tau_embedding_cleaning.toReplaceWith(siPixelClusters, tau_embedding_siPixelClusters_cleaner)
##
## Modify for the tau embedding methods reco sim step
##
from Configuration.ProcessModifiers.tau_embedding_sim_cff import tau_embedding_sim
from TauAnalysis.MCEmbeddingTools.Simulation_RECO_cff import tau_embedding_correct_hlt_vertices
tau_embedding_sim.toReplaceWith(firstStepPrimaryVerticesPreSplitting, tau_embedding_correct_hlt_vertices)

# Phase 2: mkFit final fit instead of the CKF fit (trackingCKFFit switches back)
from Configuration.ProcessModifiers.trackingCKFFit_cff import trackingCKFFit
from Configuration.Eras.Modifier_trackingPhase2PU140_cff import trackingPhase2PU140 as _trackingPhase2PU140
from Configuration.Eras.Modifier_fastSim_cff import fastSim as _fastSim
from RecoTracker.MkFit.MkFitFitProducerDefault_cfi import MkFitFitProducerDefault as _mkFitFitProducer
from RecoTracker.MkFit.mkFitOutputTrackConverter_cfi import mkFitOutputTrackConverter as _mkFitOutputTrackConverter
initialStepTrackCandidatesMkFitFitPreSplitting = _mkFitFitProducer.clone(
    config = ('', 'initialStepTrackCandidatesMkFitConfigPreSplitting'),
    tracks = 'initialStepTrackCandidatesMkFitPreSplitting',
    eventOfHits = 'mkFitEventOfHitsPreSplitting',
    mkFitPixelHits = 'mkFitSiPixelHitsPreSplitting',
    pixelCPE = 'PixelCPEGeneric',
    storeHitStates = True,
)
_initialStepTracksPreSplittingMkFitFit = _mkFitOutputTrackConverter.clone(
    mkFitEventOfHits = 'mkFitEventOfHitsPreSplitting',
    mkFitPixelHits = 'mkFitSiPixelHitsPreSplitting',
    mkFitStripHits = 'mkFitSiPhase2Hits',
    measurementTrackerEvent = 'MeasurementTrackerEventPreSplitting',
    mkFitSeeds = 'initialStepTrackCandidatesMkFitSeedsPreSplitting',
    src = 'initialStepTrackCandidatesMkFitFitPreSplitting',
    seeds = 'initialStepSeedsPreSplitting',
    algorithmName = 'initialStep',
)
_trackingMkFitFitPreSplitting = trackingMkFitInitialStepPreSplitting & _trackingPhase2PU140 & ~trackingCKFFit & ~_fastSim
_trackingMkFitFitPreSplitting.toReplaceWith(initialStepTracksPreSplitting, _initialStepTracksPreSplittingMkFitFit)
_InitialStepPreSplittingTask_mkFitFit = InitialStepPreSplittingTask.copy()
_InitialStepPreSplittingTask_mkFitFit.add(initialStepTrackCandidatesMkFitFitPreSplitting)
_trackingMkFitFitPreSplitting.toReplaceWith(InitialStepPreSplittingTask, _InitialStepPreSplittingTask_mkFitFit)
