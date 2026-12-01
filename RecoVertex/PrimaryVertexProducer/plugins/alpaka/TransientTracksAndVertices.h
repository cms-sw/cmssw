#ifndef RecoVertex_PrimaryVertexProducer_plugins_alpaka_TransientTracksAndVertices_h
#define RecoVertex_PrimaryVertexProducer_plugins_alpaka_TransientTracksAndVertices_h

#include <Eigen/Core>
#include <Eigen/Dense>

#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

// Quantities to be kept across blocks but unneeded outside of the DAClusterizer kernels
namespace reco {

  // Max vertex allowed in DA algorithm
  constexpr int maxTotalVertexForDeterministicAnnealing = 1024;
  using TrackToVertex = Eigen::Vector<float, maxTotalVertexForDeterministicAnnealing>;

  GENERATE_SOA_LAYOUT(TransientTrackForVertexSoALayout,
                      // columns: one value per track
                      SOA_COLUMN(float, sum_Z),  // partition function of the track
                      SOA_COLUMN(int, kmin),     // range of the vertices the track is compared with: kmin to kmax-1
                      SOA_COLUMN(int, kmax),
                      SOA_COLUMN(float, aux1),
                      SOA_COLUMN(float, aux2),

                      // Track-vertex association
                      SOA_EIGEN_COLUMN(TrackToVertex, vert_sw),
                      SOA_EIGEN_COLUMN(TrackToVertex, vert_se),
                      SOA_EIGEN_COLUMN(TrackToVertex, vert_swz),
                      SOA_EIGEN_COLUMN(TrackToVertex, vert_swE))

  using TransientTrackForVertexSoA = TransientTrackForVertexSoALayout<>;

  constexpr int maxTracksPerVertexForDeterministicAnnealing = 1024;
  using VertexToTrack = Eigen::Vector<float, maxTracksPerVertexForDeterministicAnnealing>;
  using VertexToTrackInt = Eigen::Vector<int, maxTracksPerVertexForDeterministicAnnealing>;
  // Per-vertex-slot scratch, in the same slots as VertexSoA
  GENERATE_SOA_LAYOUT(TransientVertexSoALayout,
                      SOA_COLUMN(float, rho),  // regularisation (prior) weight of the vertex
                      SOA_COLUMN(float, aux1),
                      SOA_COLUMN(float, aux2),
                      SOA_COLUMN(float, sw),
                      SOA_COLUMN(float, swE),
                      SOA_EIGEN_COLUMN(VertexToTrackInt, track_id),
                      SOA_EIGEN_COLUMN(VertexToTrack, track_weight))

  using TransientVertexSoA = TransientVertexSoALayout<>;
}  // namespace reco

namespace ALPAKA_ACCELERATOR_NAMESPACE::reco {
  using TransientTracksForVertexCollection = PortableCollection<::reco::TransientTrackForVertexSoA>;
  using TransientVertexCollection = PortableCollection<::reco::TransientVertexSoA>;
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::reco

#endif  // RecoVertex_PrimaryVertexProducer_plugins_alpaka_TransientTracksAndVertices_h
