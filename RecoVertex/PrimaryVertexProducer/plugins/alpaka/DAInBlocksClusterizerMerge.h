#ifndef RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerMerge_h
#define RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerMerge_h

#include "DAInBlocksClusterizerAlgo.h"
#include "DAInBlocksClusterizerPrimitives.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "HeterogeneousCore/AlpakaInterface/interface/radixSort.h"
#include <alpaka/alpaka.hpp>

//#ifndef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
//#define DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO 5
//#endif

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  using namespace cms::alpakatools;
  //////////////////////
  // Device functions //
  //////////////////////

  ALPAKA_FN_ACC __attribute__((noinline)) static void merge(
      const Acc1D& acc,
      reco::TrackForVertexDeviceCollection::View tracks,
      reco::TransientTracksForVertexCollection::View transientTracks,
      reco::VertexDeviceCollection::View vertices,
      reco::TransientVertexCollection::View transientVertices,
      DAInBlocksClusterParameters const cParams,
      double& osumtkwt,
      double& beta,
      int trackBlockSize) {
    // If two vertex are too close together, merge them
    int blockIdx = alpaka::getIdx<alpaka::Grid, alpaka::Blocks>(acc)[0u];
    int maxVerticesPerBlock = (int)1024 / alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0u];
    int nprev = vertices[blockIdx].nV();
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
    if (once_per_block(acc)) {
      printf("[DAInBlocksClusterizerAlgo::merge()] BlockIdx %i, start merging \n", blockIdx);
    }
#endif
    if (nprev < 2)
      return;
    for (int ivertexB : independent_group_elements(acc, vertices[blockIdx].nV() - 1)) {
      int ivertexO = maxVerticesPerBlock * blockIdx + ivertexB;
      int ivertex = vertices[ivertexO].order();
      int ivertexnext = vertices[ivertexO + 1].order();
      transientVertices[ivertex].aux1() = alpaka::math::abs(acc, vertices[ivertex].z() - vertices[ivertexnext].z());
    }
    alpaka::syncBlockThreads(acc);
    // Sorter things
    auto& critical_dist = alpaka::declareSharedVar<float[128], __COUNTER__>(acc);
    auto& critical_index = alpaka::declareSharedVar<float[128], __COUNTER__>(acc);
    int& ncritical = alpaka::declareSharedVar<int, __COUNTER__>(acc);
    if (once_per_block(acc)) {
      ncritical = 0;
      for (int ivertexO = maxVerticesPerBlock * blockIdx;
           ivertexO < maxVerticesPerBlock * blockIdx + vertices[blockIdx].nV() - 1;
           ivertexO += 1) {
        int ivertex = vertices[ivertexO].order();
        if (transientVertices[ivertex].aux1() < cParams.zmerge) {  // i.e., if we are to split the vertex
          critical_dist[ncritical] = alpaka::math::abs(acc, transientVertices[ivertex].aux1());
          critical_index[ncritical] = ivertexO;
          ncritical++;
          if (ncritical > 128)
            break;
        }
      }
    }  // end once_per_block
    alpaka::syncBlockThreads(acc);
    if (ncritical == 0)
      return;
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
    if (once_per_block(acc)) {
      printf("[DAInBlocksClusterizerAlgo::merge()] BlockIdx %i, %i vertices to be merged\n", blockIdx, ncritical);
    }
#endif
    int& ikO = alpaka::declareSharedVar<int, __COUNTER__>(acc);

    for (int sortO = 0; sortO < ncritical; ++sortO) {
      if (ncritical == 0 || maxVerticesPerBlock == nprev) {
        return;
      } else {
        // All threads are running the same code, to know when to exit
        if (once_per_block(acc)) {
          ikO = 0;
          double minVal = 999999.;
          for (int sort1 = 0; sort1 < ncritical; ++sort1) {
            if (critical_dist[sort1] < minVal) {
              minVal = critical_dist[sort1];
              ikO = sort1;
            }
          }
          critical_dist[ikO] = 999999.;
        }
        alpaka::syncBlockThreads(acc);
        int ivertexO = critical_index[ikO];
        int ivertex = vertices[ivertexO].order();
        int ivertexnext = blockIdx * maxVerticesPerBlock + nprev - 1;
        // A little bit of safety here. First is needed to avoid reading the -1 entry of vertices->order. Second is only needed if we go over 1024 vertices
        if (ivertexO < blockIdx * maxVerticesPerBlock + nprev - 1)
          ivertexnext = vertices[ivertexO + 1].order();
        alpaka::syncBlockThreads(acc);
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
        if (once_per_block(acc)) {
          printf("[DAInBlocksClusterizerAlgo::merge()] BlockIdx %i, merge vertex %i into vertex %i\n",
                 blockIdx,
                 ivertex,
                 ivertexnext);
        }
#endif

        if (once_per_block(acc)) {
          vertices[ivertex].isGood() = false;  // Not deleting all the info, just disable it!
          double rho = transientVertices[ivertex].rho() + transientVertices[ivertexnext].rho();
          if (rho > 1.e-40) {
            vertices[ivertexnext].z() = (transientVertices[ivertex].rho() * vertices[ivertex].z() +
                                         transientVertices[ivertexnext].rho() * vertices[ivertexnext].z()) /
                                        rho;
          } else {
            vertices[ivertexnext].z() = 0.5 * (vertices[ivertex].z() + vertices[ivertexnext].z());
          }
          transientVertices[ivertexnext].rho() = rho;
          transientVertices[ivertexnext].sw() += transientVertices[ivertex].sw();
          for (int ivertexOO = ivertexO; ivertexOO < maxVerticesPerBlock * blockIdx + nprev; ++ivertexOO) {
            vertices[ivertexOO].order() = vertices[ivertexOO + 1].order();
          }
          vertices[blockIdx].nV() = vertices[blockIdx].nV() - 1;
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_CLUSTERIZERALGO
          if (once_per_block(acc)) {
            printf("[DAInBlocksClusterizerAlgo::merge()] BlockIdx %i, merged vertex %i with z=%1.3f,rho=%1.3f\n",
                   blockIdx,
                   ivertexnext,
                   vertices[ivertexnext].z(),
                   transientVertices[ivertexnext].rho());
          }
#endif
        }  // end once_per_block
        alpaka::syncBlockThreads(acc);
        for (int resort = 0; resort < ncritical; ++resort) {
          if (critical_index[resort] > ivertexO)
            critical_index[resort]--;  // critical_index refers to the original vertices->order, so it needs to be updated
        }
        nprev = vertices[blockIdx].nV();  // And to the counter of previous vertices
        for (int itrackO : independent_group_elements(acc, trackBlockSize)) {
          int itrack = itrackO + blockIdx * trackBlockSize;
          if (transientTracks[itrack].kmax() > ivertexO + 1)
            transientTracks[itrack].kmax()--;
          if ((transientTracks[itrack].kmin() > ivertexO) ||
              ((transientTracks[itrack].kmax() < (transientTracks[itrack].kmin() + 1)) &&
               (transientTracks[itrack].kmin() > maxVerticesPerBlock * blockIdx)))
            transientTracks[itrack].kmin()--;
        }
      }
      break;
    }
    alpaka::syncBlockThreads(acc);
    set_vtx_range(acc, tracks, transientTracks, vertices, transientVertices, cParams, osumtkwt, beta, trackBlockSize);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif  // RecoVertex_PrimaryVertexProducer_plugins_alpaka_DAInBlocksClusterizerMerge_h
