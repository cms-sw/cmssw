import FWCore.ParameterSet.Config as cms

# Muon-seeded barrel layer clustering (CLUEstering): EB on the ECAL rechits in the muon regions,
# HB on the full HCAL barrel. Same chain as in HLTBarrelLayerClustersSequence.
from ..modules.hltBarrelRecHitsSoAEBMuonSeeded_cfi import *
from ..modules.hltBarrelPFRecHitsSoAEBMuonSeeded_cfi import *
from ..modules.hltBarrelCLUEsteringEBMuonSeeded_cfi import *
from ..modules.hltBarrelSoALayerClustersEBMuonSeeded_cfi import *
from ..modules.hltBarrelLayerClustersEBMuonSeeded_cfi import *
from ..modules.hltBarrelRecHitsSoAHB_cfi import *
from ..modules.hltBarrelPFRecHitsSoAHB_cfi import *
from ..modules.hltBarrelCLUEsteringHB_cfi import *
from ..modules.hltBarrelSoALayerClustersHB_cfi import *
from ..modules.hltBarrelLayerClustersHB_cfi import *

HLTBarrelLayerClustersMuonSeededSequence = cms.Sequence(
        hltBarrelRecHitsSoAEBMuonSeeded+
        hltBarrelPFRecHitsSoAEBMuonSeeded+
        hltBarrelCLUEsteringEBMuonSeeded+
        hltBarrelSoALayerClustersEBMuonSeeded+
        hltBarrelLayerClustersEBMuonSeeded+
        hltBarrelRecHitsSoAHB+
        hltBarrelPFRecHitsSoAHB+
        hltBarrelCLUEsteringHB+
        hltBarrelSoALayerClustersHB+
        hltBarrelLayerClustersHB)
