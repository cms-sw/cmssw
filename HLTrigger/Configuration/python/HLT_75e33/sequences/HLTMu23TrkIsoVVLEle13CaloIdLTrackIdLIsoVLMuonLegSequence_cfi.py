import FWCore.ParameterSet.Config as cms

from ..sequences.HLTRawToDigiSequence_cfi import *
from ..sequences.HLTItLocalRecoSequence_cfi import *
from ..sequences.HLTOtLocalRecoSequence_cfi import *
from ..sequences.HLTMuonsSequence_cfi import *
from ..modules.hltPhase2PixelFitterByHelixProjections_cfi import *
from ..modules.hltPhase2PixelTrackFilterByKinematics_cfi import *

from ..modules.hltL3fL1Mu723and720fFiltered23_cfi import *
from ..sequences.HLTPhase2L3MuonGeneralTracksSequence_cfi import *
from ..modules.hltPhase2L3MuonsTrkIsoRegionalNewdR0p3dRVeto0p005dz0p25dr0p20ChisqInfPtMin0p0Cut0p4_cfi import *
from ..modules.hltSingleMu23RelTrkIsoFiltered0p4_cfi import *

HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLMuonLegSequence = cms.Sequence(
    HLTRawToDigiSequence
    + HLTItLocalRecoSequence
    + HLTOtLocalRecoSequence
    + hltPhase2PixelFitterByHelixProjections
    + hltPhase2PixelTrackFilterByKinematics
    + HLTMuonsSequence
    + hltL3fL1Mu723and720fFiltered23
    + HLTPhase2L3MuonGeneralTracksSequence
    + hltPhase2L3MuonsTrkIsoRegionalNewdR0p3dRVeto0p005dz0p25dr0p20ChisqInfPtMin0p0Cut0p4
    + hltSingleMu23RelTrkIsoFiltered0p4
)
