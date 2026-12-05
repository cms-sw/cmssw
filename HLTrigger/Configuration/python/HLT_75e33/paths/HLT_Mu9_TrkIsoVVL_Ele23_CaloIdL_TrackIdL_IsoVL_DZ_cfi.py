import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *
from ..sequences.HLTMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLMuonLegSequence_cfi import *
from ..sequences.HLTMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLElectronLegSequence_cfi import *
from ..modules.hltTkMuonTkEle723orTkMuTkIsoEle720orTkMu20TkEle10_cfi import *
from ..modules.hltMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLDZFilter_cfi import *

HLT_Mu9_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ = cms.Path(
    HLTBeginSequence
    + hltTkMuonTkEle723orTkMuTkIsoEle720orTkMu20TkEle10
    + HLTMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLMuonLegSequence
    + HLTMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLElectronLegSequence
    + hltMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLDZFilter
    + HLTEndSequence
)
