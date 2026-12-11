#include <alpaka/alpaka.hpp>
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "TracksForDAInBlocksAlgo.h"

//#define DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO 1

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  using namespace cms::alpakatools;

  class CreateBlocksKernel {
  public:
    ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                  const reco::TrackForVertexDeviceCollection::ConstView inputTracks,
                                  reco::TrackForVertexDeviceCollection::View trackInBlocks,
                                  double blockOverlap,
                                  int32_t blockSize) const {
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
      printf("[TracksForDAInBlocksAlgo::operator()] Start creation of overlapping blocks of tracks\n");
      printf("[TracksForDAInBlocksAlgo::operator()] Parameters blockOverlap: %1.3f, blockSize %i\n",
             blockOverlap,
             blockSize);
#endif
      int32_t nTOld = inputTracks.nT();
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
      printf("[TracksForDAInBlocksAlgo::operator()] Start from nTOld %i input tracks\n", nTOld);
#endif
      // If all fit within a block, no need to split
      int32_t nBlocks = nTOld > blockSize ? int32_t((nTOld - 1) / ((1. - blockOverlap) * blockSize)) : 1;
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
      printf("[TracksForDAInBlocksAlgo::operator()] Will create nBlocks: %i\n", nBlocks);
#endif
      int32_t overlapStart = (1. - blockOverlap) * blockSize;
      // The accelerator has as much threads as blockSize, so each thread will enter once on each block
      for (int iNewTrack : uniform_elements(acc, blockSize)) {
        for (int32_t iblock = 0; iblock < nBlocks; iblock++) {  // Each thread will create -up to- one track per block
          int32_t oldIndex = (iblock * overlapStart) +
                             iNewTrack;  // I.e. first track in the block in which we are + thread in which we are
          int32_t newIndex = iNewTrack + iblock * blockSize;
          if (oldIndex >= nTOld) {
            // I.e. we reached the end of the input block
            trackInBlocks[newIndex].x() = 0.;
            trackInBlocks[newIndex].y() = 0.;
            trackInBlocks[newIndex].z() = 0.;
            trackInBlocks[newIndex].px() = 0.;
            trackInBlocks[newIndex].py() = 0.;
            trackInBlocks[newIndex].pz() = 0.;
            trackInBlocks[newIndex].weight() = 0.;
            trackInBlocks[newIndex].ttIndex() = -1;
            trackInBlocks[newIndex].dz2() = 0.;
            trackInBlocks[newIndex].oneoverdz2() = 0.;
            trackInBlocks[newIndex].dxy2AtIP() = 0.;
            trackInBlocks[newIndex].dxy2() = 0.;
            trackInBlocks[newIndex].isGood() = false;
            continue;
          }
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
          printf(
              "[TracksForDAInBlocksAlgo::operator()] iblock %i, oldIndex %i => newIndex %i, x: %1.5f, y: %1.5f, "
              "z:%1.5f\n",
              iblock,
              oldIndex,
              newIndex,
              inputTracks[oldIndex].x(),
              inputTracks[oldIndex].y(),
              inputTracks[oldIndex].z());
#endif
          // And just copy in new places
          trackInBlocks[newIndex].x() = inputTracks[oldIndex].x();
          trackInBlocks[newIndex].y() = inputTracks[oldIndex].y();
          trackInBlocks[newIndex].z() = inputTracks[oldIndex].z();
          trackInBlocks[newIndex].px() = inputTracks[oldIndex].px();
          trackInBlocks[newIndex].py() = inputTracks[oldIndex].py();
          trackInBlocks[newIndex].pz() = inputTracks[oldIndex].pz();
          trackInBlocks[newIndex].weight() = inputTracks[oldIndex].weight();
          // Relevant to keep the index at hand, as we want to reference the original reco::track later when building the reco::vertex
          trackInBlocks[newIndex].ttIndex() = inputTracks[oldIndex].ttIndex();
          trackInBlocks[newIndex].dz2() = inputTracks[oldIndex].dz2();
          trackInBlocks[newIndex].oneoverdz2() = inputTracks[oldIndex].oneoverdz2();
          trackInBlocks[newIndex].dxy2AtIP() = inputTracks[oldIndex].dxy2AtIP();
          trackInBlocks[newIndex].dxy2() = inputTracks[oldIndex].dxy2();
          trackInBlocks[newIndex].isGood() = inputTracks[oldIndex].isGood();
        }  // iblock for
      }  // iNewTrack for
      if (once_per_block(acc)) {
        trackInBlocks.nT() =
            (int32_t)(nBlocks * blockSize + nTOld -
                      (1. - blockOverlap) * blockSize *
                          alpaka::math::ceil(
                              acc,
                              nTOld /
                                  ((1. - blockOverlap) *
                                   blockSize)));  // The new number of tracks has to account for the fact that we overlapped
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
        printf("[TracksForDAInBlocksAlgo::operator()] Set nTracks to %i\n", trackInBlocks.nT());
#endif
      }
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCERPORTABLE_BLOCKALGO
      printf("[TracksForDAInBlocksAlgo::operator()] End\n");
#endif
    }  // createBlocksKernel::operator()
  };  // class createBlocksKernel

  TracksForDAInBlocksAlgo::TracksForDAInBlocksAlgo() {}  // TracksForDAInBlocksAlgo::TracksForDAInBlocksAlgo

  void TracksForDAInBlocksAlgo::createBlocks(Queue& queue,
                                             const reco::TrackForVertexDeviceCollection& inputTracks,
                                             reco::TrackForVertexDeviceCollection& trackInBlocks,
                                             int32_t bSize,
                                             double bOverlap) {
    const int threadsPerBlock = bSize;  // each thread will write nBlocks tracks
    const int blocks = 1;               // 1 block with all threads
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocks, threadsPerBlock),
                        CreateBlocksKernel{},
                        inputTracks.view(),
                        trackInBlocks.view(),
                        bOverlap,
                        bSize);
  }  // TracksForDAInBlocksAlgo::createBlocks
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE
