import FWCore.ParameterSet.Config as cms

from ..modules.hltBarrelLayerClustersEBMuonSeeded_cfi import *
from ..modules.hltBarrelLayerClustersHB_cfi import *
from ..modules.hltHGCalRecHitMuonSeeded_cfi import *
from ..modules.hltHGCalUncalibRecHitMuonSeeded_cfi import *
from ..modules.hltHgcalDigis_cfi import *
from ..modules.hltHgcalDigisMuonSeeded_cfi import *
from ..modules.hltMergeLayerClustersMuonSeeded_cfi import *
from ..modules.hltParticleFlowRecHitHBHE_cfi import *
from ..modules.hltParticleFlowRecHitHBHESoA_cfi import *
from ..sequences.HLTEcalPFClusteringMuonSeededSequence_cfi import *
from ..sequences.HLTHgcalLayerClustersMuonSeededSequence_cfi import *

HLTTICLLocalRecoMuonSeededSequence = cms.Sequence(
    hltHgcalDigis
    + hltHgcalDigisMuonSeeded
    + hltHGCalUncalibRecHitMuonSeeded
    + hltHGCalRecHitMuonSeeded
    + HLTHgcalLayerClustersMuonSeededSequence
    + hltMergeLayerClustersMuonSeeded
)

_HLTTICLLocalRecoMuonSeededSequence_withBarrel = cms.Sequence(
    hltHgcalDigis
    + hltHgcalDigisMuonSeeded
    + hltHGCalUncalibRecHitMuonSeeded
    + hltHGCalRecHitMuonSeeded
    + HLTHgcalLayerClustersMuonSeededSequence
    + HLTEcalPFClusteringMuonSeededSequence
    + hltParticleFlowRecHitHBHE
    + hltBarrelLayerClustersEBMuonSeeded
    + hltBarrelLayerClustersHB
    + hltMergeLayerClustersMuonSeeded
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(HLTTICLLocalRecoMuonSeededSequence, _HLTTICLLocalRecoMuonSeededSequence_withBarrel)

# The HBHE PF rechits come from the SoA ones when the alpaka chain is on
from Configuration.ProcessModifiers.alpaka_cff import alpaka
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
_HLTTICLLocalRecoMuonSeededSequence_withBarrel_heterogeneous = _HLTTICLLocalRecoMuonSeededSequence_withBarrel.copy()
_HLTTICLLocalRecoMuonSeededSequence_withBarrel_heterogeneous.replace(hltParticleFlowRecHitHBHE, hltParticleFlowRecHitHBHESoA+hltParticleFlowRecHitHBHE)
(ticl_barrel & (alpaka | alpakaValidationHLT)).toReplaceWith(HLTTICLLocalRecoMuonSeededSequence, _HLTTICLLocalRecoMuonSeededSequence_withBarrel_heterogeneous)
