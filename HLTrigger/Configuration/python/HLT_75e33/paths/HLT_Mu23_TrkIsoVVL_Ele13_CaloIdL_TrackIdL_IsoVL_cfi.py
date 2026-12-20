import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *
from ..sequences.HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLMuonLegSequence_cfi import *
from ..sequences.HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLElectronLegSequence_cfi import *
from ..modules.hltTkMuonTkEle723orTkMuTkIsoEle720orTkMu20TkEle10_cfi import *

HLT_Mu23_TrkIsoVVL_Ele13_CaloIdL_TrackIdL_IsoVL = cms.Path(
    HLTBeginSequence
    + hltTkMuonTkEle723orTkMuTkIsoEle720orTkMu20TkEle10
    + HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLMuonLegSequence
    + HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLElectronLegSequence
    + HLTEndSequence
)
