import FWCore.ParameterSet.Config as cms
# ------------------------------------------------------------------------------
# configure a filter to run only on the events selected by TkAlMinBias AlcaReco
from Alignment.CommonAlignmentProducer.ALCARECOPromptCalibProdSiPixelAli_cff import *
from HLTrigger.HLTfilters.hltHighLevel_cfi import *
ALCARECOTkAlMinBiasFilterForSiPixelAliHLT = hltHighLevel.clone(
    HLTPaths = ['pathALCARECOTkAlHLTTracks'], # ???
    throw = True, ## dont throw on unknown path names,
    TriggerResultsTag = "TriggerResults::RECO"
)

from Alignment.CommonAlignmentProducer.LSNumberFilter_cfi import *

# Ingredient: onlineBeamSpot
import RecoVertex.BeamSpotProducer.BeamSpotOnline_cfi
onlineBeamSpot = RecoVertex.BeamSpotProducer.BeamSpotOnline_cfi.onlineBeamSpotProducer.clone(
    useBSOnlineRecords = True,
    timeThreshold = 999999 # for express allow >48h old payloads for replays. DO NOT CHANGE
)

# Ingredient: ALCARECOTkAlMinBiasHLT
from  Alignment.CommonAlignmentProducer.ALCARECOTkAlMinBias_cff import ALCARECOTkAlMinBias
ALCARECOTkAlMinBiasHLTTracks = ALCARECOTkAlMinBias.clone(
    src = cms.InputTag("hltMergedTracks")
)

## modify input tracks for HLT Aligmment PCL during Heavy Ions
from Configuration.Eras.Modifier_pp_on_PbPb_run3_cff import pp_on_PbPb_run3
pp_on_PbPb_run3.toModify(ALCARECOTkAlMinBiasHLTTracks,
                         src = "hltMergedTracksPPOnAA")

# Ingredient: AlignmentTrackSelector
# track selector for HighPurity tracks
#-- AlignmentTrackSelector
from Alignment.CommonAlignmentProducer.AlignmentTrackSelector_cfi import AlignmentTrackSelector
SiPixelAliLooseSelectorHLT = AlignmentTrackSelector.clone(
    applyBasicCuts = True,
    #filter = True,
    src = 'ALCARECOTkAlMinBiasHLTTracks',
    trackQualities = ["loose"],
    pMin = 4.,
)

# track selection for alignment
SiPixelAliTrackSelectorHLT = SiPixelAliTrackSelector.clone( 
	src = 'SiPixelAliTrackFitterHLT',
)

# Ingredient: SiPixelAliTrackRefitter0
# refitting
from RecoTracker.IterativeTracking.InitialStep_cff import *
from RecoTracker.Configuration.RecoTrackerP5_cff import *
from RecoTracker.TrackProducer.TrackRefitter_cfi import *
# In the following use
# TrackRefitter (normal tracks), TrackRefitterP5 (cosmics) or TrackRefitterBHM (beam halo)

# Ingredient: import HLT CPE ESProducers directly to avoid going out of synch
from Alignment.CommonAlignmentProducer.HLTModulesIncludes_cff import hltESPStripCPEfromTrackAngle, hltESPPixelCPEGeneric, hltESPTTRHBWithTrackAngle

SiPixelAliTrackRefitterHLT0 = TrackRefitter.clone(
    src = 'SiPixelAliLooseSelectorHLT',   #'ALCARECOTkAlMinBias'#'ALCARECOTkAlCosmicsCTF0T' #'ALCARECOTkAlMuonIsolated'
    NavigationSchool = '',            # to avoid filling hit pattern
    TTRHBuilder = 'hltESPTTRHBWithTrackAngle',
    beamSpot = 'onlineBeamSpot'
)

SiPixelAliTrackRefitterHLT1 = SiPixelAliTrackRefitter0.clone(
    src = 'SiPixelAliTrackSelectorHLT',
    TTRHBuilder = 'hltESPTTRHBWithTrackAngle',
    beamSpot = 'onlineBeamSpot'
)

#-- Alignment producer
from Alignment.MillePedeAlignmentAlgorithm.MillePedeAlignmentAlgorithm_cfi import *
from Alignment.CommonAlignmentProducer.AlignmentProducerAsAnalyzer_cff import AlignmentProducer
SiPixelAliMilleAlignmentProducerHLT = SiPixelAliMilleAlignmentProducer.clone(
    beamSpotTag = 'onlineBeamSpot',
    tjTkAssociationMapTag = 'SiPixelAliTrackRefitterHLT1',
    algoConfig = MillePedeAlignmentAlgorithm.clone(
        binaryFile = 'milleBinaryHLT_0.dat',
        treeFile = 'treeFileHLT.root',
        monitorFile = 'millePedeMonitorHLT.root'
    )
)

# Ingredient: SiPixelAliTrackerTrackHitFilterHLT
SiPixelAliTrackerTrackHitFilterHLT = SiPixelAliTrackerTrackHitFilter.clone(
	src = 'SiPixelAliTrackRefitterHLT0'
)

# Phase-2:
# - the HLT pixel CPE is the Generic one, which does not fill the template
#   probabilities: the pixel quality cut would turn all the pixel hits into inactive hits
# - the HLT initialStep tracks can carry the same Outer Tracker hit twice in a row, which
#   gives zero-length steps in the alignment trajectories (and makes the GBL fit fail)
from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toModify(SiPixelAliTrackerTrackHitFilterHLT,
                       usePixelQualityFlag = False,
                       removeDuplicateHits = True)

# Ingredient: SiPixelAliTrackFitterHLT
import RecoTracker.TrackProducer.CTFFinalFitWithMaterial_cff as fitWithMaterial
SiPixelAliTrackFitterHLT = fitWithMaterial.ctfWithMaterialTracks.clone(
    src = 'SiPixelAliTrackerTrackHitFilterHLT',
    NavigationSchool = '',
    TTRHBuilder = 'hltESPTTRHBWithTrackAngle',
    beamSpot = 'onlineBeamSpot'
)

SiPixelAliMillePedeFileConverterHLT = cms.EDProducer( 
    "MillePedeFileConverter",
    fileDir = cms.string(SiPixelAliMilleAlignmentProducerHLT.algoConfig.fileDir.value()),
    inputBinaryFile = cms.string(SiPixelAliMilleAlignmentProducerHLT.algoConfig.binaryFile.value()),
    fileBlobLabel = cms.string(''),
)

seqALCARECOPromptCalibProdSiPixelAliHLT = cms.Sequence(
    ALCARECOTkAlMinBiasFilterForSiPixelAliHLT*
    LSNumberFilter*
    onlineBeamSpot*
    SiPixelAliLooseSelectorHLT*
    SiPixelAliTrackRefitterHLT0*
    SiPixelAliTrackerTrackHitFilterHLT*
    SiPixelAliTrackFitterHLT*
    SiPixelAliTrackSelectorHLT*
    SiPixelAliTrackRefitterHLT1*
    SiPixelAliMilleAlignmentProducerHLT*
    SiPixelAliMillePedeFileConverterHLT
)
