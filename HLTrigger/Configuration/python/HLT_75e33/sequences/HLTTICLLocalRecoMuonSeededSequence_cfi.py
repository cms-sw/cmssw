import FWCore.ParameterSet.Config as cms

from ..modules.hltHGCalRecHitMuonSeeded_cfi import *
from ..modules.hltHGCalUncalibRecHitMuonSeeded_cfi import *
from ..modules.hltHgcalDigis_cfi import *
from ..modules.hltHgcalDigisMuonSeeded_cfi import *
from ..modules.hltMergeLayerClustersMuonSeeded_cfi import *
from ..modules.hltParticleFlowRecHitHBHE_cfi import *
from ..sequences.HLTBarrelLayerClustersMuonSeededSequence_cfi import *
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
    + HLTBarrelLayerClustersMuonSeededSequence
    + hltMergeLayerClustersMuonSeeded
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(HLTTICLLocalRecoMuonSeededSequence, _HLTTICLLocalRecoMuonSeededSequence_withBarrel)
