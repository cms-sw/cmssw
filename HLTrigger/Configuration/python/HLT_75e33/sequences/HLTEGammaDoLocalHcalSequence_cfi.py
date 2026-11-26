import FWCore.ParameterSet.Config as cms

from ..modules.hltHbhereco_cfi import *
from ..modules.hltHcalDigis_cfi import *
from ..modules.hltHcalDigisSoA_cfi import *
from ..modules.hltHbheRecoSoA_cfi import *
from Configuration.ProcessModifiers.alpaka_cff import alpaka
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT

HLTEGammaDoLocalHcalSequence = cms.Sequence(hltHcalDigis+hltHbhereco)

_HLTEGammaDoLocalHcalSequence_heterogeneous = cms.Sequence(hltHcalDigis+hltHcalDigisSoA+hltHbheRecoSoA+hltHbhereco)
(alpaka | alpakaValidationHLT).toReplaceWith(HLTEGammaDoLocalHcalSequence, _HLTEGammaDoLocalHcalSequence_heterogeneous)
