import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..modules.hltSingleTkMuon22L1TkMuonFilter_cfi import *
from ..sequences.HLTPFScoutingSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *

DST_PFScouting_SingleMuon = cms.Path(
    HLTBeginSequence
    + hltSingleTkMuon22L1TkMuonFilter
    + HLTPFScoutingSequence
    + HLTEndSequence
)
