import FWCore.ParameterSet.Config as cms

# The HGCAL components, in the order of the merged layer clusters: EE, HSi, HSci, as offline
from HLTrigger.Configuration.HLT_75e33.modules.hltMergeLayerClusters_cfi import hgcal_components

# The legacy layer clusters of the HGCAL components, converted from their SoA layer clusters into one merged
# collection in one step
hltMergeLayerClustersMuonSeeded = cms.EDProducer("HGCalMergedLayerClustersFromSoAProducer",
    layerClustersSoA = cms.VInputTag(*["hltHgcalSoALayerClustersProducer" + x + "MuonSeeded" for x in hgcal_components]),
    hgcalRecHitsSoA = cms.VInputTag(*["hltHgcalSoARecHitsProducer" + x + "MuonSeeded" for x in hgcal_components]),
    hgcalRecHitsLayerClustersSoA = cms.VInputTag(*["hltHgcalSoARecHitsLayerClustersProducer" + x + "MuonSeeded" for x in hgcal_components]),
    extraLayerClusters = cms.VInputTag(),
    extraTimeLayerClusters = cms.VInputTag(),
    timeClname = cms.string("timeLayerCluster")
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel

# with the barrel, its layer clusters come after the HGCAL ones; the hadronic ones are from the full HCAL reconstruction
ticl_barrel.toModify(hltMergeLayerClustersMuonSeeded,
    extraLayerClusters = ["hltBarrelLayerClustersEBMuonSeeded",
                          "hltBarrelLayerClustersHB"],
    extraTimeLayerClusters = ["hltBarrelLayerClustersEBMuonSeeded:timeLayerCluster",
                              "hltBarrelLayerClustersHB:timeLayerCluster"]
)
