#ifndef RecoVertex_PrimaryVertexProducer_plugins_alpaka_WeightedVertexFitterAlgo_h
#define RecoVertex_PrimaryVertexProducer_plugins_alpaka_WeightedVertexFitterAlgo_h

#include "DataFormats/BeamSpot/interface/alpaka/BeamSpotDevice.h"
#include "DataFormats/VertexSoA/interface/alpaka/VertexDeviceCollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/TrackForVertexDeviceCollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/VertexTrackDeviceCollection.h"
#include "TransientTracksAndVertices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  struct FitterParameters {
    // In principle a single one, but in case we end up wanting to add more configuration to the fiter
    bool useBeamSpotConstraint;
  };

  class WeightedVertexFitterAlgo {
  public:
    WeightedVertexFitterAlgo(Queue& queue);
    void fit(Queue& queue,
             const reco::TrackForVertexDeviceCollection& deviceTrack,
             reco::VertexDeviceCollection& deviceVertex,
             reco::TransientVertexCollection& transientVertices,
             reco::VertexTrackDeviceCollection& vertexTracks,
             const BeamSpotDevice& deviceBeamSpot,
             const bool useBeamSpotConstraint);
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif  // RecoVertex_PrimaryVertexProducer_plugins_alpaka_WeightedVertexFitterAlgo_h
