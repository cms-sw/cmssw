import FWCore.ParameterSet.Config as cms

from ..modules.hltCaloMET_cfi import *
from ..sequences.HLTCaloTowersRecSequence_cfi import *

HLTCaloMETReconstruction = cms.Sequence(HLTCaloTowersRecSequence+hltCaloMET)
