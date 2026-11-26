import FWCore.ParameterSet.Config as cms

from ..modules.hltParticleFlowClusterHBHE_cfi import *
from ..modules.hltParticleFlowClusterHCAL_cfi import *
from ..modules.hltParticleFlowClusterHF_cfi import *
from ..modules.hltParticleFlowRecHitHF_cfi import *
from ..modules.hltParticleFlowClusterHBHESoA_cfi import *
from ..modules.hltHcalDigisSoA_cfi import *
from ..modules.hltHbheRecoSoA_cfi import *
from ..modules.hltParticleFlowRecHitHBHESoA_cfi import *
from ..modules.hltParticleFlowRecHitHBHE_cfi import *
from Configuration.ProcessModifiers.alpaka_cff import alpaka
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT

HLTPfClusteringHBHEHFSequence = cms.Sequence(hltParticleFlowClusterHBHE+hltParticleFlowClusterHCAL+hltParticleFlowRecHitHF+hltParticleFlowClusterHF)

_HLTPfClusteringHBHEHFSequence_heterogeneous = cms.Sequence(hltParticleFlowClusterHBHESoA+hltParticleFlowClusterHBHE+hltParticleFlowClusterHCAL+hltParticleFlowRecHitHF+hltParticleFlowClusterHF)
(alpaka | alpakaValidationHLT).toReplaceWith(HLTPfClusteringHBHEHFSequence, _HLTPfClusteringHBHEHFSequence_heterogeneous)

_HLTPfClusteringHBHEHFSequence_withSerialSync = cms.Sequence(
        hltParticleFlowClusterHBHESoA+hltParticleFlowClusterHBHE+hltParticleFlowClusterHCAL+hltParticleFlowRecHitHF+hltParticleFlowClusterHF+
        hltHcalDigisSoASerialSync+hltHbheRecoSoASerialSync+
        hltParticleFlowRecHitHBHESoASerialSync+hltParticleFlowRecHitHBHESerialSync+
        hltParticleFlowClusterHBHESoASerialSync+hltParticleFlowClusterHBHESerialSync+hltParticleFlowClusterHCALSerialSync)
alpakaValidationHLT.toReplaceWith(HLTPfClusteringHBHEHFSequence, _HLTPfClusteringHBHEHFSequence_withSerialSync)
