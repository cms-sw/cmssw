import FWCore.ParameterSet.Config as cms

# Enables alpaka based PrimaryVertexProducer, including the reco::Tracks->portable Track SoA + BS -> Vertexing to vertex SoA -> reco::Vertex
vertexInBlocksAlpaka = cms.Modifier()
