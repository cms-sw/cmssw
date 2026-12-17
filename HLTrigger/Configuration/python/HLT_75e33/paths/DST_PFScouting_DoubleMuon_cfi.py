import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..modules.hltL1SeedsForDSTPFScoutingDoubleMuon_cfi import *
from ..sequences.HLTPFScoutingSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *

DST_PFScouting_DoubleMuon = cms.Path(
    HLTBeginSequence
    + hltL1SeedsForDSTPFScoutingDoubleMuon
    + HLTPFScoutingSequence
    + HLTEndSequence
)
