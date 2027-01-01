import FWCore.ParameterSet.Config as cms
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

from ..modules.hltPhase2OtCAHitsSoA_cfi import hltPhase2OtCAHitsSoA
from ..modules.hltPhase2PixelFitterByHelixProjections_cfi import hltPhase2PixelFitterByHelixProjections
from ..modules.hltPhase2PixelTrackFilterByKinematics_cfi import hltPhase2PixelTrackFilterByKinematics
from ..modules.hltPhase2PixelTracks_cfi import hltPhase2PixelTracks
from ..modules.hltPhase2PixelTracksAndHighPtStepTrackingRegions_cfi import hltPhase2PixelTracksAndHighPtStepTrackingRegions
from ..modules.hltPhase2PixelTracksHitDoublets_cfi import hltPhase2PixelTracksHitDoublets
from ..modules.hltPhase2PixelTracksHitSeeds_cfi import hltPhase2PixelTracksHitSeeds
from ..modules.hltPhase2PixelTracksSeedLayers_cfi import hltPhase2PixelTracksSeedLayers
from ..modules.hltPhase2PixelTracksSoA_cfi import hltPhase2PixelTracksSoA
from ..modules.hltPhase2PixelTrackTorchHighPuritySelector_cfi import hltPhase2PixelTrackTorchHighPuritySelector
from ..modules.hltPhase2PixelTrackForestHighPuritySelector_cfi import hltPhase2PixelTrackForestHighPuritySelector as _hltPhase2PixelTrackForestHighPuritySelector
from ..sequences.HLTPhase2PixelVertexingSequence_cfi import *
from ..sequences.HLTBeamSpotSequence_cfi import HLTBeamSpotSequence

from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting

# The vector hit CA uses the forest selector. The module label stays the same, so the consumers do not change.
# Do this replacement before the SerialSync clone below is made.
(phase2CAVectorHits | ngtScouting).toReplaceWith(
    hltPhase2PixelTrackTorchHighPuritySelector,
    _hltPhase2PixelTrackForestHighPuritySelector
)

HLTPhase2PixelTracksAndVerticesSequence = cms.Sequence(
    HLTBeamSpotSequence
    +hltPhase2PixelFitterByHelixProjections # Currently needed by tracker muons
    +hltPhase2PixelTrackFilterByKinematics  # Currently needed by tracker muons
    +hltPhase2OtCAHitsSoA
    +hltPhase2PixelTracksSoA
    +hltPhase2PixelTrackTorchHighPuritySelector
    +hltPhase2PixelTracks
    +HLTPhase2PixelVertexingSequence
)

# Empty sequence as a placeholder to be filled when alpakaValidationHLT is active
HLTPhase2PixelTracksAndVerticesSequenceSerialSync = cms.Sequence()

hltPhase2OtCAHitsSoASerialSync = makeSerialClone(hltPhase2OtCAHitsSoA)
hltPhase2PixelTracksSoASerialSync = makeSerialClone(hltPhase2PixelTracksSoA,
    trackerRecHitsSoA = "hltPhase2OtCAHitsSoASerialSync"
)
hltPhase2PixelTrackTorchHighPuritySelectorSerialSync = makeSerialClone(
    hltPhase2PixelTrackTorchHighPuritySelector.clone(
        pixelTrackSrc = cms.InputTag("hltPhase2PixelTracksSoASerialSync")
    )
)
hltPhase2PixelTracksSerialSync = hltPhase2PixelTracks.clone(
    trackSrc = cms.InputTag("hltPhase2PixelTrackTorchHighPuritySelectorSerialSync"),
    outerTrackerRecHitSoAConverterSrc = cms.InputTag("hltPhase2OtCAHitsSoASerialSync")
)

# Sequence for CPU vs. GPU validation, to be kept in sync with default sequence
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
alpakaValidationHLT.toReplaceWith(HLTPhase2PixelTracksAndVerticesSequenceSerialSync,
    cms.Sequence(
        HLTBeamSpotSequence
        +hltPhase2PixelTracksAndHighPtStepTrackingRegions # needed by highPtTripletStep iteration
        +hltPhase2PixelFitterByHelixProjections # needed by tracker muons
        +hltPhase2PixelTrackFilterByKinematics  # needed by tracker muons
        +hltPhase2OtCAHitsSoASerialSync
        +hltPhase2PixelTracksSoASerialSync
        +hltPhase2PixelTrackTorchHighPuritySelectorSerialSync
        +hltPhase2PixelTracksSerialSync
        +HLTPhase2PixelVertexingSequenceSerialSync
    )
)

from Configuration.ProcessModifiers.hltPhase2LegacyTracking_cff import hltPhase2LegacyTracking
_HLTPhase2PixelTracksAndVerticesSequenceLegacy = cms.Sequence(
    hltPhase2PixelTracksSeedLayers
    +hltPhase2PixelTracksAndHighPtStepTrackingRegions
    +hltPhase2PixelTracksHitDoublets
    +hltPhase2PixelTracksHitSeeds
    +hltPhase2PixelFitterByHelixProjections
    +hltPhase2PixelTrackFilterByKinematics
    +hltPhase2PixelTracks
    +HLTPhase2PixelVertexingSequence
)
hltPhase2LegacyTracking.toReplaceWith(HLTPhase2PixelTracksAndVerticesSequence, _HLTPhase2PixelTracksAndVerticesSequenceLegacy)

# Vector-hit-based tracking sequence with OT vector hits.
from ..modules.hltCAOTRecHitsSoA_cfi import hltCAOTRecHitsSoA
from ..modules.hltPhase2OTVectorHitsSoA_cfi import hltPhase2OTVectorHitsSoA
from ..modules.hltSiPixelClusters_cfi import hltSiPixelClusters
from ..modules.hltSiPixelRecHits_cfi import hltSiPixelRecHits

_HLTPhase2PixelTracksAndVerticesSequenceCAVectorHits = cms.Sequence(
    HLTBeamSpotSequence
    +hltPhase2PixelTracksAndHighPtStepTrackingRegions # needed by highPtTripletStep iteration
    +hltPhase2PixelFitterByHelixProjections # Currently needed by tracker muons
    +hltPhase2PixelTrackFilterByKinematics  # Currently needed by tracker muons
    +hltSiPixelClusters                     # legacy pixel clusters for the legacy rechits
    +hltSiPixelRecHits                      # legacy pixel rechits for the legacy converter
    +hltCAOTRecHitsSoA
    +hltPhase2OTVectorHitsSoA
    +hltPhase2PixelTracksSoA                     # vector hit CA via the modifier (label preserved)
    +hltPhase2PixelTrackTorchHighPuritySelector  # forest selector via the modifier (label preserved)
    +hltPhase2PixelTracks
    +HLTPhase2PixelVertexingSequence
)

(phase2CAVectorHits | ngtScouting).toReplaceWith(
    HLTPhase2PixelTracksAndVerticesSequence,
    _HLTPhase2PixelTracksAndVerticesSequenceCAVectorHits
)

# Sequence for CPU vs. GPU validation, to be kept in sync with the vector hit sequence.
# SerialSync clones get the same modifiers so they are vector-hit aware
_HLTPhase2PixelTracksAndVerticesSequenceCAVectorHitsSerialSync = cms.Sequence(
    HLTBeamSpotSequence
    +hltPhase2PixelTracksAndHighPtStepTrackingRegions # needed by highPtTripletStep iteration
    +hltPhase2PixelFitterByHelixProjections # needed by tracker muons
    +hltPhase2PixelTrackFilterByKinematics  # needed by tracker muons
    +hltSiPixelClusters
    +hltSiPixelRecHits
    +hltCAOTRecHitsSoA
    +hltPhase2OTVectorHitsSoA
    +hltPhase2PixelTracksSoASerialSync
    +hltPhase2PixelTrackTorchHighPuritySelectorSerialSync
    +hltPhase2PixelTracksSerialSync
    +HLTPhase2PixelVertexingSequenceSerialSync
)

# the vector hit CA reads its outer-tracker hits as vector hits, not from hltPhase2OtCAHitsSoASerialSync
(phase2CAVectorHits | ngtScouting).toModify(hltPhase2PixelTracksSoASerialSync, trackerRecHitsSoA = '')

((phase2CAVectorHits | ngtScouting) & alpakaValidationHLT).toReplaceWith(
    HLTPhase2PixelTracksAndVerticesSequenceSerialSync,
    _HLTPhase2PixelTracksAndVerticesSequenceCAVectorHitsSerialSync
)
