#include "DAInBlocksClusterizerPrimitives.h"
#include "DAInBlocksClusterizerMerge.h"
#include "DAInBlocksClusterizerSplit.h"
#include "DAInBlocksClusterizerThermalize.h"
#include "DAInBlocksClusterizerReSplit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  using namespace cms::alpakatools;
  //////////////////////
  // Device functions //
  //////////////////////

  class ReSplitTracksKernel {
  public:
    ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                  reco::TrackForVertexDeviceCollection::View tracks,
                                  reco::TransientTracksForVertexCollection::View transientTracks,
                                  reco::VertexDeviceCollection::View vertices,
                                  reco::TransientVertexCollection::View transientVertices,
                                  DAInBlocksClusterParameters const cParams,
                                  double* beta_,
                                  double* osumtkwt_,
                                  int trackBlockSize) const {
      int blockIdx = alpaka::getIdx<alpaka::Grid, alpaka::Blocks>(acc)[0u];  // Block number inside grid

      double& beta = alpaka::declareSharedVar<double, __COUNTER__>(acc);
      double& osumtkwt = alpaka::declareSharedVar<double, __COUNTER__>(acc);

      if (once_per_block(acc)) {
        beta = beta_[blockIdx];
        osumtkwt = osumtkwt_[blockIdx];
      }
      alpaka::syncBlockThreads(acc);
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
      if (once_per_block(acc)) {
        printf("[DAInBlocksClusterizerReSplitTracks::operator()] BlockIdx %i, beta=%1.3f \n", blockIdx, beta);
      }
#endif
      // And split those with tension
      reSplitTracks(acc, tracks, transientTracks, vertices, transientVertices, cParams, osumtkwt, beta, trackBlockSize);
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
      if (once_per_block(acc)) {
        printf("[DAInBlocksClusterizerReSplitTracks::operator()] BlockIdx %i, end\n", blockIdx);
      }
#endif
      alpaka::syncBlockThreads(acc);
    }
  };  // class kernel

  void DAInBlocksClusterizerAlgo::resplit_tracks(Queue& queue,
                                                 reco::TrackForVertexDeviceCollection& deviceTrack,
                                                 reco::TransientTracksForVertexCollection& transientTrack,
                                                 reco::VertexDeviceCollection& deviceVertex,
                                                 reco::TransientVertexCollection& transientVertex,
                                                 DAInBlocksClusterParameters const cParams,
                                                 int32_t nBlocks,
                                                 int32_t blockSize) {
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(nBlocks, blockSize),
                        ReSplitTracksKernel{},
                        deviceTrack.view(),
                        transientTrack.view(),
                        deviceVertex.view(),
                        transientVertex.view(),
                        cParams,
                        beta_.data(),
                        osumtkwt_.data(),
                        blockSize);
  }  // DAInBlocksClusterizerAlgo::resplit_tracks
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE
