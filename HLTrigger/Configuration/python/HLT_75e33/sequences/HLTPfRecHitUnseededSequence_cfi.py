import FWCore.ParameterSet.Config as cms

from ..modules.hltParticleFlowRecHitECALUnseeded_cfi import *
from ..modules.hltParticleFlowRecHitHBHE_cfi import *
from ..modules.hltParticleFlowRecHitHBHESoA_cfi import *
from ..modules.hltHcalDigisSoA_cfi import *
from ..modules.hltHbheRecoSoA_cfi import *
from Configuration.ProcessModifiers.alpaka_cff import alpaka
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT

HLTPfRecHitUnseededSequence = cms.Sequence(hltParticleFlowRecHitECALUnseeded+hltParticleFlowRecHitHBHE)

_HLTPfRecHitUnseededSequence_heterogeneous = cms.Sequence(hltParticleFlowRecHitECALUnseeded+hltParticleFlowRecHitHBHESoA+hltParticleFlowRecHitHBHE)
(alpaka | alpakaValidationHLT).toReplaceWith(HLTPfRecHitUnseededSequence, _HLTPfRecHitUnseededSequence_heterogeneous)

_HLTPfRecHitUnseededSequence_withSerialSync = cms.Sequence(
        hltParticleFlowRecHitECALUnseeded+hltParticleFlowRecHitHBHESoA+hltParticleFlowRecHitHBHE+
        hltHcalDigisSoASerialSync+hltHbheRecoSoASerialSync+
        hltParticleFlowRecHitHBHESoASerialSync+hltParticleFlowRecHitHBHESerialSync)
alpakaValidationHLT.toReplaceWith(HLTPfRecHitUnseededSequence, _HLTPfRecHitUnseededSequence_withSerialSync)
