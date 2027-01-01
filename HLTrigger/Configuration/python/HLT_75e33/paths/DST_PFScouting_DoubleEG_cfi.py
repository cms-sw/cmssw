import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..modules.hltL1SeedsForDSTPFScoutingDoubleEG_cfi import *
from ..sequences.HLTPFScoutingSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *

DST_PFScouting_DoubleEG = cms.Path(
    HLTBeginSequence
    + hltL1SeedsForDSTPFScoutingDoubleEG
    + HLTPFScoutingSequence
    + HLTEndSequence
)
