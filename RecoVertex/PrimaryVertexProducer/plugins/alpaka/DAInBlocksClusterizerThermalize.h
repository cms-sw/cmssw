#ifndef RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerThermalize_h
#define RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerThermalize_h

#include "DAInBlocksClusterizerAlgo.h"
#include "DAInBlocksClusterizerPrimitives.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "HeterogeneousCore/AlpakaInterface/interface/radixSort.h"

//#ifndef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
//#define DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO 5
//#endif

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  using namespace cms::alpakatools;
  //////////////////////
  // Device functions //
  //////////////////////

  ALPAKA_FN_ACC __attribute__((noinline)) static void thermalize(
      const Acc1D& acc,
      reco::TrackForVertexDeviceCollection::View tracks,
      reco::TransientTracksForVertexCollection::View transientTracks,
      reco::VertexDeviceCollection::View vertices,
      reco::TransientVertexCollection::View transientVertices,
      DAInBlocksClusterParameters const cParams,
      double& osumtkwt,
      double& beta,
      double delta_highT,
      double rho0,
      int trackBlockSize) {
    // At a fixed temperature, iterate vertex position update until stable
    int blockIdx = alpaka::getIdx<alpaka::Grid, alpaka::Blocks>(acc)[0u];
    int maxVerticesPerBlock = (int)1024 / alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0u];
    int niter = 0;
    double zrange_min = 0.1;  // Hard coded as it is in CPU
    auto& z0 = alpaka::declareSharedVar<float[1024], __COUNTER__>(acc);
    double delta_max = cParams.delta_lowT;
    if (cParams.convergence_mode == 0) {
      delta_max = delta_highT;
    } else if (cParams.convergence_mode == 1) {
      delta_max = cParams.delta_lowT / alpaka::math::sqrt(acc, alpaka::math::max(acc, beta, 1.0));
    }
    int maxIterations = 1000;
    set_vtx_range(acc, tracks, transientTracks, vertices, transientVertices, cParams, osumtkwt, beta, trackBlockSize);
    alpaka::syncBlockThreads(acc);
    if (once_per_block(acc)) {
      for (int k = 0; k < vertices[blockIdx].nV(); k++)
        z0[k] = vertices[vertices[maxVerticesPerBlock * blockIdx + k].order()].z();
    }
    alpaka::syncBlockThreads(acc);
    // Accumulator of variations
    double delta_sum_range = 0;
    while (niter++ < maxIterations) {
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
      if (once_per_block(acc)) {
        printf("[DAInBlocksClusterizerAlgo::thermalize()] BlockIdx %i, thermalize at beta=%1.3f, iteration %i\n",
               blockIdx,
               beta,
               niter);
      }
#endif
      update(acc,
             tracks,
             transientTracks,
             vertices,
             transientVertices,
             cParams,
             osumtkwt,
             beta,
             rho0,
             false,
             trackBlockSize);
      double dmax = 0.;
      for (int ivertexO = maxVerticesPerBlock * blockIdx;
           ivertexO < maxVerticesPerBlock * blockIdx + vertices[blockIdx].nV();
           ivertexO++) {
        int ivertex = vertices[ivertexO].order();
        if (alpaka::math::abs(acc, transientVertices[ivertex].aux1()) >= dmax)
          dmax = alpaka::math::abs(acc, transientVertices[ivertex].aux1());
      }
      delta_sum_range += dmax;
      // If a vertex moved too much we reassign
      if (delta_sum_range > zrange_min) {
        bool reassign = false;
        for (int k = 0; k < vertices[blockIdx].nV(); k++) {
          if (alpaka::math::abs(acc, vertices[vertices[maxVerticesPerBlock * blockIdx + k].order()].z() - z0[k]) >
              zrange_min) {
            reassign = true;
            break;
          }
        }
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
        if (once_per_block(acc)) {
          printf(
              "[DAInBlocksClusterizerAlgo::thermalize()] BlockIdx %i, thermalize at beta=%1.3f, iteration %i. Found "
              "delta_sum_range=%1.3f, dmax=%1.3f, will redo track-vertex assignament\n",
              blockIdx,
              beta,
              niter,
              delta_sum_range,
              dmax);
        }
#endif
        if (reassign) {
          set_vtx_range(
              acc, tracks, transientTracks, vertices, transientVertices, cParams, osumtkwt, beta, trackBlockSize);
          delta_sum_range = 0.;
          alpaka::syncBlockThreads(acc);
          if (once_per_block(acc)) {
            for (int k = 0; k < vertices[blockIdx].nV(); k++)
              z0[k] = vertices[vertices[maxVerticesPerBlock * blockIdx + k].order()].z();
          }
          alpaka::syncBlockThreads(acc);
        }
      }
      if (dmax < delta_max) {
        update(acc,
               tracks,
               transientTracks,
               vertices,
               transientVertices,
               cParams,
               osumtkwt,
               beta,
               0.0,
               true,
               trackBlockSize);

#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
        if (once_per_block(acc)) {
          printf(
              "[DAInBlocksClusterizerAlgo::thermalize()] BlockIdx %i, thermalize at beta=%1.3f, iteration %i. Found "
              "delta_sum_range=%1.3f, dmax=%1.3f, all vertices stable enough to stop thermalizing\n",
              blockIdx,
              beta,
              niter,
              delta_sum_range,
              dmax);
          dump(acc, beta, vertices, transientVertices);
        }
#endif
        break;
      }
    }  // end while
  }  // thermalize

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif  // RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerThermalize_h
