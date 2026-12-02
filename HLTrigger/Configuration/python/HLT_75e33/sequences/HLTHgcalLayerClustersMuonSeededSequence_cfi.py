import FWCore.ParameterSet.Config as cms

from ..modules.hltHgcalSoARecHitsProducerMuonSeeded_cfi import *
from ..modules.hltHgcalSoARecHitsLayerClustersProducerMuonSeeded_cfi import *
from ..modules.hltHgcalSoALayerClustersProducerMuonSeeded_cfi import *
from ..modules.hltHgcalSoARecHitsProducerHSiMuonSeeded_cfi import *
from ..modules.hltHgcalSoARecHitsLayerClustersProducerHSiMuonSeeded_cfi import *
from ..modules.hltHgcalSoALayerClustersProducerHSiMuonSeeded_cfi import *
from ..modules.hltHgcalSoARecHitsProducerHSciMuonSeeded_cfi import *
from ..modules.hltHgcalSoARecHitsLayerClustersProducerHSciMuonSeeded_cfi import *
from ..modules.hltHgcalSoALayerClustersProducerHSciMuonSeeded_cfi import *

HLTHgcalLayerClustersMuonSeededSequence = cms.Sequence(
    hltHgcalSoARecHitsProducerMuonSeeded
    + hltHgcalSoARecHitsLayerClustersProducerMuonSeeded
    + hltHgcalSoALayerClustersProducerMuonSeeded
    + hltHgcalSoARecHitsProducerHSiMuonSeeded
    + hltHgcalSoARecHitsLayerClustersProducerHSiMuonSeeded
    + hltHgcalSoALayerClustersProducerHSiMuonSeeded
    + hltHgcalSoARecHitsProducerHSciMuonSeeded
    + hltHgcalSoARecHitsLayerClustersProducerHSciMuonSeeded
    + hltHgcalSoALayerClustersProducerHSciMuonSeeded
)
