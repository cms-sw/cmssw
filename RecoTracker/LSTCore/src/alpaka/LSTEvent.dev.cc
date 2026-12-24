#include "HeterogeneousCore/AlpakaInterface/interface/CopyToDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/warpsize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "LSTEvent.h"

#include "EtaPhiGrid.h"
#include "Hit.h"
#include "HitBuckets.h"
#include "Kernels.h"
#include "MiniDoublet.h"
#include "ObjectCompaction.h"
#include "PixelQuintuplet.h"
#include "PixelTriplet.h"
#include "Quadruplet.h"
#include "Quintuplet.h"
#include "Segment.h"
#include "TrackCandidate.h"
#include "Triplet.h"

#include <cmath>

using Device = ALPAKA_ACCELERATOR_NAMESPACE::Device;
using Queue = ALPAKA_ACCELERATOR_NAMESPACE::Queue;
using Acc1D = ALPAKA_ACCELERATOR_NAMESPACE::Acc1D;
using Acc2D = ALPAKA_ACCELERATOR_NAMESPACE::Acc2D;
using Acc3D = ALPAKA_ACCELERATOR_NAMESPACE::Acc3D;

using namespace ALPAKA_ACCELERATOR_NAMESPACE::lst;

namespace {
  // Size of a typed buffer in MB, for the memory accounting.
  template <typename TBuf>
  float bufferMB(TBuf const& buf) {
    return alpaka::getExtentProduct(buf) * sizeof(alpaka::Elem<TBuf>) / 1e6f;
  }

  // Largest grid extent in the slowest dimension of TAcc, from the device's 3D grid limits; one block on the CPU
  // backends, where each block runs on one thread at a fixed cost (the kernels' grid-stride loops cover the rest).
  template <typename TAcc>
  unsigned int maxGridBlocks(alpaka_common::Vec3D const& maxGridBlockExtent) {
    if constexpr (cms::alpakatools::requires_single_thread_per_block_v<TAcc>) {
      return 1u;
    } else {
      return alpaka::getExtentVecEnd<alpaka::Dim<TAcc>>(maxGridBlockExtent)[0];
    }
  }

  // Work division flat over n elements in y (threadsY per block, threadsX threads for the inner loop of each).
  auto makeFlatWorkDivY(alpaka_common::Vec3D const& maxGridBlockExtent,
                        unsigned int n,
                        unsigned int threadsY,
                        unsigned int threadsX) {
    return cms::alpakatools::make_workdiv<Acc2D>(
        {std::clamp(cms::alpakatools::divide_up_by(n, threadsY), 1u, maxGridBlocks<Acc2D>(maxGridBlockExtent)), 1u},
        {threadsY, threadsX});
  }

  // One block: cellStart = exclusive prefix sum of cellCount plus the total at [nCells], and cellCount becomes the fill
  // cursor. Each thread sums a contiguous chunk of cells; a block scan gives their offsets.
  struct ScanCellCounts {
    // Largest block: one chunk sum per thread in shared memory; blockPrefixScan scans at most warpSize^2 of them.
    static constexpr unsigned int kMaxThreads = 1024;
    static_assert(cms::alpakatools::warpSize == 1 ||
                      kMaxThreads <= cms::alpakatools::warpSize * cms::alpakatools::warpSize,
                  "blockPrefixScan takes at most warpSize^2 elements");

    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  unsigned int nCells,
                                  unsigned int* __restrict__ cellCount,
                                  unsigned int* __restrict__ cellStart) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));
      auto& chunkSums = alpaka::declareSharedVar<unsigned int[kMaxThreads], __COUNTER__>(acc);
      auto& scanWorkspace = alpaka::declareSharedVar<unsigned int[cms::alpakatools::warpSize], __COUNTER__>(acc);
      const unsigned int nThreads = alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u];
      const unsigned int tid = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      ALPAKA_ASSERT_ACC(nThreads <= kMaxThreads);

      const unsigned int chunk = cms::alpakatools::divide_up_by(nCells, nThreads);
      const unsigned int begin = cms::alpakatools::idx_min(tid * chunk, nCells);
      const unsigned int end = cms::alpakatools::idx_min(begin + chunk, nCells);
      unsigned int sum = 0;
      for (unsigned int c = begin; c < end; ++c)
        sum += cellCount[c];
      chunkSums[tid] = sum;
      // The scan of the warp totals reads all warpSize entries, also those past the last warp of this block.
      if (tid < cms::alpakatools::warpSize)
        scanWorkspace[tid] = 0;
      alpaka::syncBlockThreads(acc);
      cms::alpakatools::blockPrefixScan(acc, chunkSums, static_cast<int32_t>(nThreads), scanWorkspace);  // inclusive
      if (tid == nThreads - 1)
        cellStart[nCells] = chunkSums[tid];
      unsigned int offset = chunkSums[tid] - sum;
      for (unsigned int c = begin; c < end; ++c) {
        const unsigned int count = cellCount[c];
        cellStart[c] = offset;
        cellCount[c] = offset;
        offset += count;
      }
    }
  };

  // Per-cell counts and offsets of a cleaning grid or hit-bucket list, filled by count pass -> scanCellCounts -> fill
  // pass: count is the fill cursor after the scan, start holds the offsets and the total at [nCells].
  struct CellOffsets {
    unsigned int nCells;
    cms::alpakatools::device_buffer<Device, unsigned int[]> count;
    cms::alpakatools::device_buffer<Device, unsigned int[]> start;
  };

  CellOffsets makeCellOffsets(Queue& queue, unsigned int nCells) {
    CellOffsets cells{nCells,
                      cms::alpakatools::make_device_buffer<unsigned int[]>(queue, nCells),
                      cms::alpakatools::make_device_buffer<unsigned int[]>(queue, nCells + 1)};
    alpaka::memset(queue, cells.count, 0u);
    return cells;
  }

  void scanCellCounts(Queue& queue, CellOffsets& cells) {
    // One block of the largest size ScanCellCounts takes; each thread sums one chunk of cells.
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(1, ScanCellCounts::kMaxThreads),
                        ScanCellCounts{},
                        cells.nCells,
                        cells.count.data(),
                        cells.start.data());
  }

  // Work division flat over nObjects for the count and fill passes of the cleaning grids and hit buckets.
  auto makeCellFillWorkDiv(alpaka_common::Vec3D const& maxGridBlockExtent, unsigned int nObjects) {
    constexpr unsigned int kThreadsPerBlock = 64;
    return cms::alpakatools::make_workdiv<Acc1D>(
        std::clamp(
            cms::alpakatools::divide_up_by(nObjects, kThreadsPerBlock), 1u, maxGridBlocks<Acc1D>(maxGridBlockExtent)),
        kThreadsPerBlock);
  }
}  // namespace

void LSTEvent::initSync() {
  alpaka::wait(queue_);  // other calls can be asynchronous

  //reset the arrays
  for (int i = 0; i < 6; i++) {
    n_minidoublets_by_layer_barrel_[i] = 0;
    n_segments_by_layer_barrel_[i] = 0;
    n_triplets_by_layer_barrel_[i] = 0;
    n_quintuplets_by_layer_barrel_[i] = 0;
    n_quadruplets_by_layer_barrel_[i] = 0;
    if (i < 5) {
      n_minidoublets_by_layer_endcap_[i] = 0;
      n_segments_by_layer_endcap_[i] = 0;
      n_triplets_by_layer_endcap_[i] = 0;
      n_quintuplets_by_layer_endcap_[i] = 0;
      n_quadruplets_by_layer_endcap_[i] = 0;
    }
  }
}

void LSTEvent::resetEventSync() {
  alpaka::wait(queue_);  // synchronize to reset consistently
  //reset the arrays
  for (int i = 0; i < 6; i++) {
    n_minidoublets_by_layer_barrel_[i] = 0;
    n_segments_by_layer_barrel_[i] = 0;
    n_triplets_by_layer_barrel_[i] = 0;
    n_quintuplets_by_layer_barrel_[i] = 0;
    n_quadruplets_by_layer_barrel_[i] = 0;
    if (i < 5) {
      n_minidoublets_by_layer_endcap_[i] = 0;
      n_segments_by_layer_endcap_[i] = 0;
      n_triplets_by_layer_endcap_[i] = 0;
      n_quintuplets_by_layer_endcap_[i] = 0;
      n_quadruplets_by_layer_endcap_[i] = 0;
    }
  }
  memoryAllocatedMB_ = 0;
  memoryLiveMB_ = 0;
  memoryPeakLiveMB_ = 0;
  lstInputDC_ = nullptr;
  hitsDC_.reset();
  rangesDC_.reset();
  miniDoubletsDC_.reset();
  miniDoubletsBuildDC_.reset();
  segmentsT3CountsDC_.reset();
  miniDoubletsT5BuildDC_.reset();
  segmentsDC_.reset();
  pixelSegmentsDC_.reset();
  tripletsDC_.reset();
  tripletsListRangesDC_.reset();
  quintupletsDC_.reset();
  trackCandidatesBaseDC_.reset();
  trackCandidatesExtendedDC_.reset();
  pixelTripletsDC_.reset();
  pixelQuintupletsDC_.reset();
  quadrupletsDC_.reset();

  lstInputHC_.reset();
  hitsHC_.reset();
  rangesHC_.reset();
  miniDoubletsHC_.reset();
  miniDoubletsBuildHC_.reset();
  segmentsHC_.reset();
  pixelSegmentsHC_.reset();
  tripletsHC_.reset();
  quintupletsHC_.reset();
  pixelTripletsHC_.reset();
  pixelQuintupletsHC_.reset();
  trackCandidatesBaseHC_.reset();
  trackCandidatesExtendedHC_.reset();
  modulesHC_.reset();
  quadrupletsHC_.reset();
}

void LSTEvent::trackAllocatedMB(double mb) {
  memoryAllocatedMB_ += mb;
  trackTransientMB(mb);
}

void LSTEvent::trackTransientMB(double mb) {
  memoryLiveMB_ += mb;
  memoryPeakLiveMB_ = std::max(memoryPeakLiveMB_, memoryLiveMB_);
}

template <typename TDC, typename THC>
void LSTEvent::releaseDeviceCollection(std::optional<TDC>& dc, std::optional<THC>& hc) {
  if (!dc)
    return;
  if (objectsStatistics_)
    memoryLiveMB_ -= alpaka::getExtentProduct(dc->buffer()) / 1e6;
  if (keepHostCopies_ && !hc) {
    if constexpr (std::is_same_v<Device, DevHost>) {
      hc.emplace(std::move(*dc));  // same type on the host backend: the buffer moves to the host readers
    } else {
      hc.emplace(cms::alpakatools::CopyToHost<TDC>::copyAsync(queue_, *dc));
    }
  }
  // Queue-ordered free: the caching allocator reuses the block only after the queued work that reads it.
  dc.reset();
}

template <typename TDC>
void LSTEvent::releaseDeviceCollection(std::optional<TDC>& dc) {
  if (!dc)
    return;
  if (objectsStatistics_)
    memoryLiveMB_ -= alpaka::getExtentProduct(dc->buffer()) / 1e6;
  dc.reset();
}

void LSTEvent::addInputToEvent(LSTInputDeviceCollection const* lstInputDC) {
  lstInputDC_ = lstInputDC;

  pixelSize_ = lstInputDC_->size()[1];
  pixelModuleIndex_ = pixelMapping_.pixelModuleIndex;
}

void LSTEvent::addHitToEvent() {
  if (!hitsDC_) {
    const int32_t nHits = lstInputDC_->size()[0];
    hitsDC_.emplace(queue_, nHits, nModules_);
    auto buf = hitsDC_->buffer();
    alpaka::memset(queue_, buf, 0xff);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(hitsDC_->buffer()) / 1e6;
      trackAllocatedMB(mb);
      lstWarning("[MEM] Hits: {} allocated ({:.1f} MB)", nHits, mb);
    }
  }

  if (!rangesDC_) {
    rangesDC_.emplace(queue_, nLowerModules_ + 1);
    auto buf = rangesDC_->buffer();
    alpaka::memset(queue_, buf, 0xff);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(rangesDC_->buffer()) / 1e6;
      trackAllocatedMB(mb);
      lstWarning("[MEM] Ranges: {} allocated ({:.1f} MB)", nLowerModules_ + 1, mb);
    }
  }

  auto const hit_loop_workdiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256);

  alpaka::exec<Acc1D>(queue_,
                      hit_loop_workdiv,
                      HitLoopKernel{},
                      nModules_,
                      modules_.const_view().modules(),
                      lstInputDC_->const_view().hits(),
                      hitsDC_->view().extended(),
                      hitsDC_->view().ranges());

  auto const module_ranges_workdiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256);

  alpaka::exec<Acc1D>(queue_,
                      module_ranges_workdiv,
                      ModuleRangesKernel{},
                      modules_.const_view().modules(),
                      hitsDC_->view().ranges(),
                      nLowerModules_);
}

void LSTEvent::addPixelSegmentToEvent() {
  if (pixelSize_ == n_max_pixel_segments_per_module) {
    lstWarning(
        "\
          *********************************************************\n\
          * Warning: Pixel line segments may be truncated.        *\n\
          * You need to increase n_max_pixel_segments_per_module. *\n\
          *********************************************************");
  }

  if (!pixelSegmentsDC_) {
    pixelSegmentsDC_.emplace(queue_, pixelSize_);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(pixelSegmentsDC_->buffer()) / 1e6;
      trackAllocatedMB(mb);
      lstWarning("[MEM] PixelSegments: {} allocated ({:.1f} MB)", pixelSize_, mb);
    }
  }

  auto const addPixelSegmentToEvent_workdiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256);

  alpaka::exec<Acc1D>(queue_,
                      addPixelSegmentToEvent_workdiv,
                      AddPixelSegmentToEventKernel{},
                      rangesDC_->const_view(),
                      lstInputDC_->const_view().hits(),
                      lstInputDC_->const_view().hitsIT(),
                      lstInputDC_->const_view().pixelSeeds(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->view().segments(),
                      pixelSegmentsDC_->view(),
                      pixelModuleIndex_,
                      pixelSize_);
}

void LSTEvent::createMiniDoublets() {
  // CreateMiniDoublets reads the pass mask that CountMiniDoublets fills, so both run once per event.
  if (miniDoubletsDC_)
    lstLogicError("LSTEvent::createMiniDoublets: mini-doublets already created in this event");

  // Hit pairs accepted by CountMiniDoublets, one bit mask per lower hit (indexed by hit); transient.
  const int32_t nHits = lstInputDC_->size()[0];
  auto mdPassMask_buf = cms::alpakatools::make_device_buffer<MDPassMaskType[]>(queue_, nHits);
  float mdPassMaskMB = 0;
  if (objectsStatistics_) {
    mdPassMaskMB = bufferMB(mdPassMask_buf);
    trackTransientMB(mdPassMaskMB);
    lstWarning("[MEM] (transient) MiniDoublet pass masks: {} hits ({:.1f} MB)", nHits, mdPassMaskMB);
  }

  auto rangesOccupancy = rangesDC_->view();

  // Zero the occupancy array so CountMiniDoublets's atomicAdd starts from 0.
  auto miniDoubletModuleOccupancy_view =
      cms::alpakatools::make_device_view(queue_, rangesOccupancy.miniDoubletModuleOccupancy());
  alpaka::memset(queue_, miniDoubletModuleOccupancy_view, 0u);

  // Set the pixel slot to 2 * pixelSize_. pixelModuleIndex_ == nLowerModules_ by construction
  // (ModuleMethods.h sets the pixel detId's index to nLowerModules), so a single memcpy is enough.
  auto pixelMaxMDs_buf_h = cms::alpakatools::make_host_buffer<int>(queue_);
  *pixelMaxMDs_buf_h.data() = 2 * pixelSize_;
  auto dst_view_miniDoubletModuleOccupancyPix =
      cms::alpakatools::make_device_view(queue_, rangesOccupancy.miniDoubletModuleOccupancy()[pixelModuleIndex_]);
  alpaka::memcpy(queue_, dst_view_miniDoubletModuleOccupancyPix, pixelMaxMDs_buf_h);

  // Lower modules over y, their lower hits over x (tuning values; the kernel uses no warp-level operations).
  constexpr unsigned int kMDCountModulesPerBlock = 2;
  constexpr unsigned int kMDCountLowerHitThreads = 64;
  auto const countMiniDoublets_workDiv = cms::alpakatools::make_workdiv<Acc2D>(
      {std::min(cms::alpakatools::divide_up_by(nLowerModules_, kMDCountModulesPerBlock),
                maxGridBlocks<Acc2D>(maxGridBlockExtent_)),
       1u},
      {kMDCountModulesPerBlock, kMDCountLowerHitThreads});

  alpaka::exec<Acc2D>(queue_,
                      countMiniDoublets_workDiv,
                      CountMiniDoublets{},
                      modules_.const_view().modules(),
                      lstInputDC_->const_view().hits(),
                      hitsDC_->const_view().extended(),
                      hitsDC_->const_view().ranges(),
                      rangesDC_->view(),
                      mdPassMask_buf.data(),
                      ptCut_,
                      clustSizeCut_);

  auto const createMDArrayRangesGPU_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      createMDArrayRangesGPU_workDiv,
                      CreateMDArrayRangesGPU{},
                      modules_.const_view().modules(),
                      rangesDC_->view());

  auto nTotalMDs_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTotalMDs_buf_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalMDs());
  alpaka::memcpy(queue_, nTotalMDs_buf_h, nTotalMDs_buf_d);
  alpaka::wait(queue_);  // wait to get the data before manipulation

  nTotalMDsOT_ = *nTotalMDs_buf_h.data();
  *nTotalMDs_buf_h.data() += 2 * pixelSize_;
  unsigned int nTotalMDs = *nTotalMDs_buf_h.data();

  miniDoubletsDC_.emplace(queue_, nTotalMDs, nLowerModules_ + 1);
  miniDoubletsBuildDC_.emplace(queue_, nTotalMDs);
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(miniDoubletsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] MiniDoublets: {} allocated ({:.1f} MB)", nTotalMDs, mb);
    mb = alpaka::getExtentProduct(miniDoubletsBuildDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] MiniDoubletsBuild: {} allocated ({:.1f} MB)", nTotalMDs, mb);
  }

  auto mdsOccupancy = miniDoubletsDC_->view().miniDoubletsOccupancy();
  auto nMDs_view = cms::alpakatools::make_device_view(queue_, mdsOccupancy.nMDs());
  auto totOccupancyMDs_view = cms::alpakatools::make_device_view(queue_, mdsOccupancy.totOccupancyMDs());
  alpaka::memset(queue_, nMDs_view, 0u);
  alpaka::memset(queue_, totOccupancyMDs_view, 0u);

  auto connView = cms::alpakatools::make_device_view(queue_, miniDoubletsBuildDC_->view().connectedMax());
  alpaka::memset(queue_, connView, 0u);

  unsigned int mdSize = pixelSize_ * 2;
  auto src_view_mdSize = cms::alpakatools::make_host_view(mdSize);

  auto dst_view_nMDs = cms::alpakatools::make_device_view(queue_, mdsOccupancy.nMDs()[pixelModuleIndex_]);
  alpaka::memcpy(queue_, dst_view_nMDs, src_view_mdSize);

  auto dst_view_totOccupancyMDs =
      cms::alpakatools::make_device_view(queue_, mdsOccupancy.totOccupancyMDs()[pixelModuleIndex_]);
  alpaka::memcpy(queue_, dst_view_totOccupancyMDs, src_view_mdSize);

  alpaka::wait(queue_);  // FIXME: remove synch after inputs refactored to be in pinned memory

  // Lower modules over y, their lower hits over x (tuning values; the kernel uses no warp-level operations).
  constexpr unsigned int kMDCreateModulesPerBlock = 4;
  constexpr unsigned int kMDCreateLowerHitThreads = 32;
  auto const createMiniDoublets_workDiv = cms::alpakatools::make_workdiv<Acc2D>(
      {std::min(cms::alpakatools::divide_up_by(nLowerModules_, kMDCreateModulesPerBlock),
                maxGridBlocks<Acc2D>(maxGridBlockExtent_)),
       1u},
      {kMDCreateModulesPerBlock, kMDCreateLowerHitThreads});

  alpaka::exec<Acc2D>(queue_,
                      createMiniDoublets_workDiv,
                      CreateMiniDoublets{},
                      modules_.const_view().modules(),
                      lstInputDC_->const_view().hits(),
                      hitsDC_->const_view().extended(),
                      hitsDC_->const_view().ranges(),
                      miniDoubletsDC_->view().miniDoublets(),
                      miniDoubletsBuildDC_->view(),
                      miniDoubletsDC_->view().miniDoubletsOccupancy(),
                      rangesDC_->const_view(),
                      mdPassMask_buf.data(),
                      ptCut_,
                      clustSizeCut_);

  // Pixel MDs (two per pLS) at the pixel-module slots reserved above.
  auto const addPixelMiniDoublets_workdiv =
      cms::alpakatools::make_workdiv<Acc1D>(std::min(max_blocks, maxGridBlocks<Acc1D>(maxGridBlockExtent_)), 256);

  alpaka::exec<Acc1D>(queue_,
                      addPixelMiniDoublets_workdiv,
                      AddPixelMiniDoubletsToEventKernel{},
                      modules_.const_view().modules(),
                      rangesDC_->const_view(),
                      lstInputDC_->const_view().hits(),
                      hitsDC_->const_view().extended(),
                      lstInputDC_->const_view().pixelSeeds(),
                      miniDoubletsDC_->view().miniDoublets(),
                      miniDoubletsBuildDC_->view(),
                      pixelModuleIndex_,
                      pixelSize_);

  auto const addMiniDoubletRangesToEventExplicit_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      addMiniDoubletRangesToEventExplicit_workDiv,
                      AddMiniDoubletRangesToEventExplicit{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->view().miniDoubletsOccupancy(),
                      rangesDC_->view(),
                      hitsDC_->const_view().ranges());

  if (objectsStatistics_) {
    addMiniDoubletsToEventExplicit();
    memoryLiveMB_ -= mdPassMaskMB;
  }

  // Last reader of the Hits collection.
  releaseDeviceCollection(hitsDC_, hitsHC_);
}

void LSTEvent::createSegmentsWithModuleMap() {
  // Called once per event: the segments are created into a count-sized candidate scratch (MD pair + outer
  // module only), then written at exact, module-ordered slots by compactSegments(); the scratch is freed here.
  // MD pairs accepted by CountMiniDoubletConnections, kSegPassMaskWords words per inner OT MD; transient.
  auto segPassMask_buf =
      cms::alpakatools::make_device_buffer<SegPassMaskWordType[]>(queue_, nTotalMDsOT_ * kSegPassMaskWords);
  alpaka::memset(queue_, segPassMask_buf, 0u);
  // First mask bit of each connected module slot of each inner module, filled by CountMiniDoubletConnections; transient.
  auto segSlotOffsets_buf =
      cms::alpakatools::make_device_buffer<uint16_t[]>(queue_, nLowerModules_ * max_connected_modules);
  float segPassMaskMB = 0;
  if (objectsStatistics_) {
    segPassMaskMB = bufferMB(segPassMask_buf) + bufferMB(segSlotOffsets_buf);
    trackTransientMB(segPassMaskMB);
    lstWarning(
        "[MEM] (transient) Segment pass masks and slot offsets: {} MDs ({:.1f} MB)", nTotalMDsOT_, segPassMaskMB);
  }

  // One block per inner module: connected modules over y, their MD pairs over x (tuning values; the kernel uses no
  // warp-level operations).
  constexpr unsigned int kLSConnectedModulesPerBlock = 2;
  constexpr unsigned int kLSPairThreads = 64;
  auto const countMDConn_workDiv = cms::alpakatools::make_workdiv<Acc3D>(
      {std::min<unsigned int>(nLowerModules_, maxGridBlocks<Acc3D>(maxGridBlockExtent_)), 1, 1},
      {1, kLSConnectedModulesPerBlock, kLSPairThreads});

  alpaka::exec<Acc3D>(queue_,
                      countMDConn_workDiv,
                      CountMiniDoubletConnections{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      miniDoubletsBuildDC_->view(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      rangesDC_->const_view(),
                      segPassMask_buf.data(),
                      segSlotOffsets_buf.data(),
                      ptCut_);

  auto const createSegmentArrayRanges_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      createSegmentArrayRanges_workDiv,
                      CreateSegmentArrayRanges{},
                      modules_.const_view().modules(),
                      rangesDC_->view(),
                      miniDoubletsBuildDC_->const_view(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy());

  auto rangesOccupancy = rangesDC_->view();
  auto nTotalSegments_view_h = cms::alpakatools::make_host_view(nTotalSegmentsOT_);
  auto nTotalSegments_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalSegs());
  alpaka::memcpy(queue_, nTotalSegments_view_h, nTotalSegments_view_d);
  alpaka::wait(queue_);  // wait to get the value before manipulation

  SegmentCandidatesDeviceCollection candidatesDC(queue_, nTotalSegmentsOT_, nLowerModules_ + 1);
  double candidatesMB = 0;
  if (objectsStatistics_) {
    // Transient: live until the end of this function, not added to the allocated total.
    candidatesMB = alpaka::getExtentProduct(candidatesDC.buffer()) / 1e6;
    trackTransientMB(candidatesMB);
    lstWarning("[MEM] (transient) SegmentCandidates: {} allocated ({:.1f} MB)", nTotalSegmentsOT_, candidatesMB);
  }

  auto segmentsOccupancy = candidatesDC.view().segmentsOccupancy();
  auto nSegments_view = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.nSegments());
  auto totOccupancySegments_view = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.totOccupancySegments());
  alpaka::memset(queue_, nSegments_view, 0u);
  alpaka::memset(queue_, totOccupancySegments_view, 0u);

  auto src_view_size = cms::alpakatools::make_host_view(pixelSize_);

  auto dst_view_segments = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.nSegments()[pixelModuleIndex_]);
  alpaka::memcpy(queue_, dst_view_segments, src_view_size);

  auto dst_view_totOccupancySegments =
      cms::alpakatools::make_device_view(queue_, segmentsOccupancy.totOccupancySegments()[pixelModuleIndex_]);
  alpaka::memcpy(queue_, dst_view_totOccupancySegments, src_view_size);

  // One block per inner module, its (connected module, inner MD) items over x (tuning value; no warp-level operations).
  constexpr unsigned int kLSCreateItemThreads = 128;
  auto const createSegments_workDiv = cms::alpakatools::make_workdiv<Acc2D>(
      {std::min<unsigned int>(nLowerModules_, maxGridBlocks<Acc2D>(maxGridBlockExtent_)), 1},
      {1, kLSCreateItemThreads});

  alpaka::exec<Acc2D>(queue_,
                      createSegments_workDiv,
                      CreateSegments{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      miniDoubletsBuildDC_->const_view(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      candidatesDC.view().candidates(),
                      candidatesDC.view().segmentsOccupancy(),
                      rangesDC_->view(),
                      segPassMask_buf.data(),
                      segSlotOffsets_buf.data(),
                      ptCut_);

  compactSegments(candidatesDC);
  if (objectsStatistics_)
    memoryLiveMB_ -= candidatesMB + segPassMaskMB;

  auto const addSegmentRangesToEventExplicit_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      addSegmentRangesToEventExplicit_workDiv,
                      AddSegmentRangesToEventExplicit{},
                      modules_.const_view().modules(),
                      segmentsDC_->view().segmentsOccupancy(),
                      rangesDC_->view());

  if (objectsStatistics_) {
    addSegmentsToEventExplicit();
  }

  // Last reader of the build-only MD columns (FillCompactSegments in compactSegments reads them).
  releaseDeviceCollection(miniDoubletsBuildDC_, miniDoubletsBuildHC_);
}

void LSTEvent::compactSegments(SegmentCandidatesDeviceCollection const& candidatesDC) {
  // Compact segment collection: OT segments at module-ordered offsets (prefix sum of nSegments), then the pLS
  // slots (filled later by addPixelSegmentToEvent at segmentModuleIndices[pixel] = nCompactOT).
  auto compactOffsets_buf = cms::alpakatools::make_device_buffer<int[]>(queue_, nLowerModules_ + 1);

  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                      ComputeCompactSegmentOffsets{},
                      modules_.const_view().modules(),
                      candidatesDC.const_view().segmentsOccupancy(),
                      rangesDC_->view(),
                      compactOffsets_buf.data());

  auto nCompactOT_view_h = cms::alpakatools::make_host_view(nTotalSegmentsOT_);
  auto nCompactOT_view_d = cms::alpakatools::make_device_view(queue_, rangesDC_->view().nTotalSegs());
  alpaka::memcpy(queue_, nCompactOT_view_h, nCompactOT_view_d);
  alpaka::wait(queue_);
  nTotalSegments_ = nTotalSegmentsOT_ + pixelSize_;

  segmentsDC_.emplace(queue_, nTotalSegments_, nLowerModules_ + 1);

  auto const fillCompactSegments_workDiv = cms::alpakatools::make_workdiv<Acc1D>(
      std::min<unsigned int>(nLowerModules_, maxGridBlocks<Acc1D>(maxGridBlockExtent_)), 128);
  alpaka::exec<Acc1D>(queue_,
                      fillCompactSegments_workDiv,
                      FillCompactSegments{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      miniDoubletsBuildDC_->const_view(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      rangesDC_->const_view(),
                      candidatesDC.const_view().candidates(),
                      candidatesDC.const_view().segmentsOccupancy(),
                      compactOffsets_buf.data(),
                      segmentsDC_->view().segments(),
                      ptCut_);

  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                      SetCompactSegmentModuleIndices{},
                      modules_.const_view().modules(),
                      candidatesDC.const_view().segmentsOccupancy(),
                      compactOffsets_buf.data(),
                      segmentsDC_->view().segmentsOccupancy(),
                      rangesDC_->view());

  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(segmentsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] Segments: {} allocated ({:.1f} MB)", nTotalSegments_, mb);
  }
}

void LSTEvent::createTriplets() {
  // per-segment T3 counter, OT segments only (the pLSs follow the OT segments); sizes the creation buffer
  segmentsT3CountsDC_.emplace(queue_, nTotalSegmentsOT_);
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(segmentsT3CountsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] SegmentsT3Counts: {} allocated ({:.1f} MB)", nTotalSegmentsOT_, mb);
  }
  auto segConnView = cms::alpakatools::make_device_view(queue_, segmentsT3CountsDC_->view().connectedMax());
  alpaka::memset(queue_, segConnView, 0u);

  // Segments grouped by inner MD, live only in this stage: the T3 kernels visit only the segments at the shared MD.
  using SegByMDBuf = cms::alpakatools::device_buffer<Device, uint32_t[]>;
  std::optional<SegByMDBuf> nSegByMD_buf, offsetSegByMD_buf, indexSegByMD_buf;
  nSegByMD_buf.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue_, nTotalMDsOT_));
  alpaka::memset(queue_, *nSegByMD_buf, 0u);
  offsetSegByMD_buf.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue_, nTotalMDsOT_));
  indexSegByMD_buf.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue_, nTotalSegmentsOT_));
  std::optional<cms::alpakatools::device_buffer<Device, uint16_t[]>> segInnerLowerModule_buf;
  segInnerLowerModule_buf.emplace(cms::alpakatools::make_device_buffer<uint16_t[]>(queue_, nTotalSegmentsOT_));
  // Pass / loose-pointing bits per inner segment from CountSegmentConnections, read by CreateTriplets.
  using T3MaskBuf = cms::alpakatools::device_buffer<Device, T3PassMaskType[]>;
  std::optional<T3MaskBuf> t3PassMask_buf, t3LoosePointingMask_buf;
  t3PassMask_buf.emplace(cms::alpakatools::make_device_buffer<T3PassMaskType[]>(queue_, nTotalSegmentsOT_));
  alpaka::memset(queue_, *t3PassMask_buf, 0u);
  t3LoosePointingMask_buf.emplace(cms::alpakatools::make_device_buffer<T3PassMaskType[]>(queue_, nTotalSegmentsOT_));
  alpaka::memset(queue_, *t3LoosePointingMask_buf, 0u);
  float segByMDMB = 0;
  if (objectsStatistics_) {
    segByMDMB = bufferMB(*nSegByMD_buf) + bufferMB(*offsetSegByMD_buf) + bufferMB(*indexSegByMD_buf) +
                bufferMB(*segInnerLowerModule_buf) + bufferMB(*t3PassMask_buf) + bufferMB(*t3LoosePointingMask_buf);
    trackTransientMB(segByMDMB);
    lstWarning(
        "[MEM] (transient) SegmentsByInnerMD and T3 pass masks: {} segments ({:.1f} MB)", nTotalSegmentsOT_, segByMDMB);
  }
  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(nLowerModules_, 128),
                      FillSegmentsByInnerMD{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      segmentsDC_->const_view().segments(),
                      segmentsDC_->const_view().segmentsOccupancy(),
                      rangesDC_->const_view(),
                      static_cast<const unsigned int*>(nullptr),  // all OT segments
                      static_cast<const uint32_t*>(nullptr),
                      nSegByMD_buf->data(),
                      offsetSegByMD_buf->data(),
                      indexSegByMD_buf->data(),
                      segInnerLowerModule_buf->data());

  // Flat over the inner segments (not one module per block), for the counting and the first creation step. Block shape:
  // inner segments in y, their outer segments over x (tuning values; the kernels use no warp-level operations).
  constexpr unsigned int kT3InnerSegmentsPerBlock = 16;
  constexpr unsigned int kT3OuterSegmentThreads = 16;
  auto const t3InnerSegments_workDiv =
      makeFlatWorkDivY(maxGridBlockExtent_, nTotalSegmentsOT_, kT3InnerSegmentsPerBlock, kT3OuterSegmentThreads);

  alpaka::exec<Acc2D>(queue_,
                      t3InnerSegments_workDiv,
                      CountSegmentConnections{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsT3CountsDC_->view(),
                      segmentsDC_->view().segments(),
                      ptCut_,
                      nSegByMD_buf->data(),
                      offsetSegByMD_buf->data(),
                      indexSegByMD_buf->data(),
                      segInnerLowerModule_buf->data(),
                      nTotalSegmentsOT_,
                      t3PassMask_buf->data(),
                      t3LoosePointingMask_buf->data());

  auto const createTripletArrayRanges_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      createTripletArrayRanges_workDiv,
                      CreateTripletArrayRanges{},
                      modules_.const_view().modules(),
                      rangesDC_->view(),
                      segmentsT3CountsDC_->const_view(),
                      segmentsDC_->const_view().segmentsOccupancy());

  auto rangesOccupancy = rangesDC_->view();
  auto maxTriplets_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto maxTriplets_buf_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalTrips());
  alpaka::memcpy(queue_, maxTriplets_buf_h, maxTriplets_buf_d);

  // Allocate and copy nSegments from device to host (only nLowerModules in OT, not the +1 with pLSs)
  auto nSegments_buf_h = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  auto nSegments_buf_d = cms::alpakatools::make_device_view(
      queue_, segmentsDC_->const_view().segmentsOccupancy().nSegments(), nLowerModules_);
  alpaka::memcpy(queue_, nSegments_buf_h, nSegments_buf_d, nLowerModules_);

  // ... same for module_nConnectedModules
  // FIXME: replace by ES host data
  auto modules = modules_.const_view().modules();
  auto module_nConnectedModules_buf_h = cms::alpakatools::make_host_buffer<uint16_t[]>(queue_, nLowerModules_);
  auto module_nConnectedModules_buf_d =
      cms::alpakatools::make_device_view(queue_, modules.nConnectedModules(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_nConnectedModules_buf_h, module_nConnectedModules_buf_d, nLowerModules_);

  alpaka::wait(queue_);  // wait for the loose count, nSegments and module_nConnectedModules before using them

  tripletsListRangesDC_.emplace(queue_, nTotalSegmentsOT_, nTotalMDsOT_);
  double listRangesMB = 0;
  if (objectsStatistics_) {
    listRangesMB = alpaka::getExtentProduct(tripletsListRangesDC_->buffer()) / 1e6;
    trackAllocatedMB(listRangesMB);
  }
  auto nBySegment_view = cms::alpakatools::make_device_view(
      queue_, tripletsListRangesDC_->view().tripletsRangesBySegment().n(), nTotalSegmentsOT_);
  alpaka::memset(queue_, nBySegment_view, 0u);
  auto nByMD_view =
      cms::alpakatools::make_device_view(queue_, tripletsListRangesDC_->view().tripletCountsByMD().n(), nTotalMDsOT_);
  alpaka::memset(queue_, nByMD_view, 0u);

  // Creation buffer, sized by the loose count; its triplets are compacted into tripletsDC_ below.
  unsigned int nLooseTriplets = *maxTriplets_buf_h.data();
  TripletsBuildDeviceCollection looseTripletsDC(queue_, nLooseTriplets, nLowerModules_, nLooseTriplets);
  double looseMB = 0;
  if (objectsStatistics_) {
    // Transient: live until the end of this function, not added to the allocated total.
    looseMB = alpaka::getExtentProduct(looseTripletsDC.buffer()) / 1e6;
    trackTransientMB(looseMB);
  }
  auto looseOccupancy = looseTripletsDC.view().tripletsOccupancy();
  auto nTriplets_view = cms::alpakatools::make_device_view(queue_, looseOccupancy.nTriplets());
  alpaka::memset(queue_, nTriplets_view, 0u);
  auto totOccupancyTriplets_view = cms::alpakatools::make_device_view(queue_, looseOccupancy.totOccupancyTriplets());
  alpaka::memset(queue_, totOccupancyTriplets_view, 0u);

  uint16_t nonZeroModules = 0;
  auto const* nSegments = nSegments_buf_h.data();
  auto const* module_nConnectedModules = module_nConnectedModules_buf_h.data();

  // Allocate host index and fill it directly
  auto index_buf_h = cms::alpakatools::make_host_buffer<uint16_t[]>(queue_, nLowerModules_);
  auto* index = index_buf_h.data();

  for (uint16_t innerLowerModuleIndex = 0; innerLowerModuleIndex < nLowerModules_; innerLowerModuleIndex++) {
    uint16_t nConnectedModules = module_nConnectedModules[innerLowerModuleIndex];
    unsigned int nInnerSegments = nSegments[innerLowerModuleIndex];
    if (nConnectedModules != 0 and nInnerSegments != 0) {
      index[nonZeroModules] = innerLowerModuleIndex;
      nonZeroModules++;
    }
  }

  // Allocate and copy to device index
  auto index_gpu_buf = cms::alpakatools::make_device_buffer<uint16_t[]>(queue_, nLowerModules_);

  if (nonZeroModules > 0) {
    alpaka::memcpy(queue_, index_gpu_buf, index_buf_h, nonZeroModules);
    // Slots of the creation buffer that receive no match keep this flag (skipped by CreateTripletsFromMatches).
    auto scratchFlags_view =
        cms::alpakatools::make_device_view(queue_, looseTripletsDC.view().scratch().flags(), nLooseTriplets);
    alpaka::memset(queue_, scratchFlags_view, kT3EmptySlot);

    // Per-module cursor of the stored matches (step 1 is flat over the segments).
    auto matchCount_buf = cms::alpakatools::make_device_buffer<uint32_t[]>(queue_, nLowerModules_);
    alpaka::memset(queue_, matchCount_buf, 0u);
    alpaka::exec<Acc2D>(queue_,
                        t3InnerSegments_workDiv,
                        CreateTriplets{},
                        modules_.const_view().modules(),
                        miniDoubletsDC_->const_view().miniDoublets(),
                        segmentsT3CountsDC_->const_view(),
                        segmentsDC_->const_view().segments(),
                        looseTripletsDC.view().scratch(),
                        rangesDC_->view(),
                        ptCut_,
                        nSegByMD_buf->data(),
                        offsetSegByMD_buf->data(),
                        indexSegByMD_buf->data(),
                        segInnerLowerModule_buf->data(),
                        nTotalSegmentsOT_,
                        matchCount_buf.data(),
                        t3PassMask_buf->data(),
                        t3LoosePointingMask_buf->data());
    constexpr unsigned int kMatchesPerBlock = 256;
    alpaka::exec<Acc1D>(
        queue_,
        cms::alpakatools::make_workdiv<Acc1D>(
            std::max(cms::alpakatools::divide_up_by(nLooseTriplets, kMatchesPerBlock), 1u), kMatchesPerBlock),
        CreateTripletsFromMatches{},
        miniDoubletsDC_->const_view().miniDoublets(),
        segmentsDC_->const_view().segments(),
        looseTripletsDC.view().triplets(),
        looseTripletsDC.view().tripletsOccupancy(),
        looseTripletsDC.view().scratch(),
        tripletsListRangesDC_->view().tripletsRangesBySegment(),
        tripletsListRangesDC_->view().tripletCountsByMD(),
        rangesDC_->view(),
        segInnerLowerModule_buf->data(),
        nLooseTriplets,
        ptCut_);
  }

  // Last reader of the per-segment T3 counter and of the segments-by-MD list.
  releaseDeviceCollection(segmentsT3CountsDC_);
  nSegByMD_buf.reset();
  offsetSegByMD_buf.reset();
  indexSegByMD_buf.reset();
  segInnerLowerModule_buf.reset();
  t3PassMask_buf.reset();
  t3LoosePointingMask_buf.reset();
  if (objectsStatistics_)
    memoryLiveMB_ -= segByMDMB;

  // Compact module offsets (module order) and their total, then the compact buffer.
  auto compactT3Indices_buf = cms::alpakatools::make_device_buffer<int[]>(queue_, nLowerModules_ + 1);
  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                      CompactModuleOffsetsKernel{},
                      static_cast<unsigned int>(nLowerModules_),
                      looseOccupancy.nTriplets().data(),
                      rangesOccupancy.tripletModuleIndices().data(),
                      compactT3Indices_buf.data());
  auto looseModuleIndices_buf = cms::alpakatools::make_device_buffer<int[]>(queue_, nLowerModules_);
  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nLowerModules_, 256), 256),
                      SetCompactTripletModuleIndices{},
                      modules_.const_view().modules(),
                      looseTripletsDC.const_view().tripletsOccupancy(),
                      compactT3Indices_buf.data(),
                      rangesDC_->view(),
                      looseModuleIndices_buf.data());
  alpaka::memcpy(queue_, maxTriplets_buf_h, maxTriplets_buf_d);
  alpaka::wait(queue_);  // wait for the exact count before using it

  unsigned int nTotalTriplets = *maxTriplets_buf_h.data();
  tripletsDC_.emplace(queue_, nTotalTriplets, nLowerModules_, nTotalTriplets);
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(tripletsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] Triplets: {} allocated ({:.1f} MB)", nTotalTriplets, mb + listRangesMB);
    lstWarning("[MEM] (transient) Triplets creation buffer: {} slots ({:.1f} MB)", nLooseTriplets, looseMB);
  }

  auto tripletsOccupancy = tripletsDC_->view().tripletsOccupancy();
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_device_view(queue_, tripletsOccupancy.nTriplets(), nLowerModules_),
                 cms::alpakatools::make_device_view(queue_, looseOccupancy.nTriplets(), nLowerModules_));
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_device_view(queue_, tripletsOccupancy.totOccupancyTriplets(), nLowerModules_),
                 cms::alpakatools::make_device_view(queue_, looseOccupancy.totOccupancyTriplets(), nLowerModules_));

  if (nonZeroModules > 0) {
    auto const compactTriplets_workDiv = cms::alpakatools::make_workdiv<Acc3D>({nonZeroModules, 1, 1}, {1, 16, 16});
    alpaka::exec<Acc3D>(queue_,
                        compactTriplets_workDiv,
                        CompactTriplets{},
                        segmentsDC_->const_view().segments(),
                        segmentsDC_->const_view().segmentsOccupancy(),
                        looseTripletsDC.const_view().triplets(),
                        looseTripletsDC.const_view().tripletsOccupancy(),
                        tripletsDC_->view().triplets(),
                        tripletsDC_->view().tripletsBySegment(),
                        tripletsListRangesDC_->view().tripletsRangesBySegment(),
                        rangesDC_->const_view(),
                        looseModuleIndices_buf.data(),
                        index_gpu_buf.data(),
                        nonZeroModules);
  }
  if (objectsStatistics_)
    memoryLiveMB_ -= looseMB;

  if (objectsStatistics_) {
    addTripletsToEventExplicit();
  }
}

void LSTEvent::compactPixelQuintuplets(Queue& queue) {
  auto nPT5_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue);
  alpaka::memcpy(
      queue, nPT5_buf_h, cms::alpakatools::make_device_view(queue, (*pixelQuintupletsDC_)->nPixelQuintuplets()));
  auto triedPT5_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue);
  if (objectsStatistics_)  // attempts, for the verbose report
    alpaka::memcpy(queue,
                   triedPT5_buf_h,
                   cms::alpakatools::make_device_view(queue, (*pixelQuintupletsDC_)->totOccupancyPixelQuintuplets()));
  alpaka::wait(queue);  // the compact size is needed on the host
  const unsigned int nPT5 = *nPT5_buf_h.data();
  if (objectsStatistics_ && *triedPT5_buf_h.data() > nPT5)
    lstWarning("pT5 cap reached: {} pixel quintuplets dropped (fixed cap, not a counting shortfall)",
               *triedPT5_buf_h.data() - nPT5);

  if (objectsStatistics_)
    memoryLiveMB_ -= alpaka::getExtentProduct(pixelQuintupletsDC_->buffer()) / 1e6;
  PixelQuintupletsDeviceCollection compactPT5(queue, nPT5);
  if (nPT5 > 0)
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nPT5, 128), 128),
                        CompactPrefixObjects{},
                        nPT5,
                        pixelQuintupletsDC_->const_view(),
                        compactPT5.view());
  alpaka::memcpy(queue,
                 cms::alpakatools::make_device_view(queue, compactPT5->nPixelQuintuplets()),
                 cms::alpakatools::make_device_view(queue, (*pixelQuintupletsDC_)->nPixelQuintuplets()));
  alpaka::memcpy(queue,
                 cms::alpakatools::make_device_view(queue, compactPT5->totOccupancyPixelQuintuplets()),
                 cms::alpakatools::make_device_view(queue, (*pixelQuintupletsDC_)->totOccupancyPixelQuintuplets()));
  pixelQuintupletsDC_.emplace(std::move(compactPT5));
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(pixelQuintupletsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] PixelQuintuplets: {} allocated ({:.1f} MB)", nPT5, mb);
  }
}

void LSTEvent::compactPixelTriplets(Queue& queue) {
  auto nPT3_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue);
  alpaka::memcpy(queue, nPT3_buf_h, cms::alpakatools::make_device_view(queue, (*pixelTripletsDC_)->nPixelTriplets()));
  auto triedPT3_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue);
  if (objectsStatistics_)  // attempts, for the verbose report
    alpaka::memcpy(queue,
                   triedPT3_buf_h,
                   cms::alpakatools::make_device_view(queue, (*pixelTripletsDC_)->totOccupancyPixelTriplets()));
  alpaka::wait(queue);  // the compact size is needed on the host
  const unsigned int nPT3 = *nPT3_buf_h.data();
  if (objectsStatistics_ && *triedPT3_buf_h.data() > nPT3)
    lstWarning("pT3 cap reached: {} pixel triplets dropped (fixed cap, not a counting shortfall)",
               *triedPT3_buf_h.data() - nPT3);

  if (objectsStatistics_)
    memoryLiveMB_ -= alpaka::getExtentProduct(pixelTripletsDC_->buffer()) / 1e6;
  PixelTripletsDeviceCollection compactPT3(queue, nPT3);
  if (nPT3 > 0)
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nPT3, 128), 128),
                        CompactPrefixObjects{},
                        nPT3,
                        pixelTripletsDC_->const_view(),
                        compactPT3.view());
  alpaka::memcpy(queue,
                 cms::alpakatools::make_device_view(queue, compactPT3->nPixelTriplets()),
                 cms::alpakatools::make_device_view(queue, (*pixelTripletsDC_)->nPixelTriplets()));
  alpaka::memcpy(queue,
                 cms::alpakatools::make_device_view(queue, compactPT3->totOccupancyPixelTriplets()),
                 cms::alpakatools::make_device_view(queue, (*pixelTripletsDC_)->totOccupancyPixelTriplets()));
  pixelTripletsDC_.emplace(std::move(compactPT3));
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(pixelTripletsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] PixelTriplets: {} allocated ({:.1f} MB)", nPT3, mb);
  }
}

void LSTEvent::compactQuadruplets(Queue& queue, uint16_t nEligibleT4Modules) {
  auto rangesOccupancy = rangesDC_->view();
  auto quadrupletsOccupancyLoose = quadrupletsDC_->const_view().quadrupletsOccupancy();
  // Compact quadruplet offsets (module order) and their total.
  auto compactT4Indices_buf = cms::alpakatools::make_device_buffer<int[]>(queue, nLowerModules_ + 1);
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                      CompactModuleOffsetsKernel{},
                      static_cast<unsigned int>(nLowerModules_),
                      quadrupletsOccupancyLoose.nQuadruplets().data(),
                      rangesOccupancy.quadrupletModuleIndices().data(),
                      compactT4Indices_buf.data());
  auto nT4_buf_h = cms::alpakatools::make_host_buffer<int>(queue);
  alpaka::memcpy(
      queue, nT4_buf_h, cms::alpakatools::make_device_view(queue, compactT4Indices_buf.data()[nLowerModules_]));
  // Same sum over the attempts, for the verbose report: the T4 slots come from the counting kernel (no fixed cap),
  // so a drop means the counting kernel undercounted.
  auto triedT4_buf_h = cms::alpakatools::make_host_buffer<int>(queue);
  if (objectsStatistics_) {
    auto triedT4Indices_buf = cms::alpakatools::make_device_buffer<int[]>(queue, nLowerModules_ + 1);
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                        CompactModuleOffsetsKernel{},
                        static_cast<unsigned int>(nLowerModules_),
                        quadrupletsOccupancyLoose.totOccupancyQuadruplets().data(),
                        rangesOccupancy.quadrupletModuleIndices().data(),
                        triedT4Indices_buf.data());
    alpaka::memcpy(
        queue, triedT4_buf_h, cms::alpakatools::make_device_view(queue, triedT4Indices_buf.data()[nLowerModules_]));
  }
  alpaka::wait(queue);  // the compact size is needed on the host
  const unsigned int nT4 = *nT4_buf_h.data();
  if (objectsStatistics_ && *triedT4_buf_h.data() > *nT4_buf_h.data())
    lstWarning("Counting-kernel overflow, objects dropped: {} quadruplets", *triedT4_buf_h.data() - *nT4_buf_h.data());

  if (objectsStatistics_)
    memoryLiveMB_ -= alpaka::getExtentProduct(quadrupletsDC_->buffer()) / 1e6;
  QuadrupletsDeviceCollection compactT4(queue, nT4, nLowerModules_);
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(std::max((int)nEligibleT4Modules, 1), 128),
                      CompactModuleObjects{},
                      static_cast<unsigned int>(nLowerModules_),
                      rangesOccupancy.indicesOfEligibleT4Modules().data(),
                      static_cast<unsigned int>(nEligibleT4Modules),
                      quadrupletsOccupancyLoose.nQuadruplets().data(),
                      rangesOccupancy.quadrupletModuleIndices().data(),
                      compactT4Indices_buf.data(),
                      quadrupletsDC_->const_view().quadruplets(),
                      compactT4.view().quadruplets(),
                      quadrupletsOccupancyLoose,
                      compactT4.view().quadrupletsOccupancy());
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nLowerModules_, 256), 256),
                      SetCompactModuleIndices{},
                      static_cast<unsigned int>(nLowerModules_),
                      quadrupletsOccupancyLoose.nQuadruplets().data(),
                      compactT4Indices_buf.data(),
                      rangesOccupancy.quadrupletModuleIndices().data(),
                      rangesOccupancy.quadrupletModuleOccupancy().data());
  quadrupletsDC_.emplace(std::move(compactT4));
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(quadrupletsDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] Quadruplets: {} allocated ({:.1f} MB)", nT4, mb);
  }
}

void LSTEvent::createTrackCandidates(bool no_pls_dupclean, bool tc_pls_triplets) {
  // The pT5s and pT3s are compacted: their counts are the collection sizes.
  const unsigned int nPT5 = pixelQuintupletsDC_->const_view().metadata().size();
  const unsigned int nPT3 = pixelTripletsDC_->const_view().metadata().size();
  {
    // Own scope: the buffers of this step are released before the next step allocates.
    // pT3 x pT5 cross cleaning through an eta-phi grid of the pT5 seeds (count, scan, fill, then 3x3 neighbourhood).
    const EtaPhiGrid grid(std::sqrt(kCrossCleanpT3DR2));
    auto cells = makeCellOffsets(queue_, grid.nCells());
    auto cellPT5s_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nPT5);
    auto const gridFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, nPT5);

    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelQuintupletSeedGrid{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelQuintupletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, cells);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelQuintupletSeedGrid{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelQuintupletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        cellPT5s_buf.data());
    // pT3s on y, the pT5s of the cells around their pLS on x.
    constexpr unsigned int kPT3sPerBlock = 4;
    constexpr unsigned int kCellPT5Threads = 32;
    alpaka::exec<Acc2D>(queue_,
                        makeFlatWorkDivY(maxGridBlockExtent_, nPT3, kPT3sPerBlock, kCellPT5Threads),
                        CrossCleanpT3{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        pixelTripletsDC_->view(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelQuintupletsDC_->const_view(),
                        grid,
                        cells.start.data(),
                        cellPT5s_buf.data());
  }

  // Pull nEligibleT5Modules from the device.
  auto rangesOccupancy = rangesDC_->view();
  auto nEligibleModules_buf_h = cms::alpakatools::make_host_buffer<uint16_t>(queue_);
  auto nEligibleModules_buf_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nEligibleT5Modules());
  alpaka::memcpy(queue_, nEligibleModules_buf_h, nEligibleModules_buf_d);
  alpaka::wait(queue_);  // wait to get the values before using
  auto const nEligibleModules = *nEligibleModules_buf_h.data();

  {
    // Own scope: the buffers of this step are released before the next step allocates.
    // T5 duplicate removal on an eta-phi grid of the alive T5s, one block per eligible T5 module.
    const EtaPhiGrid grid(kT5DupWindow);
    auto const nT5Slots = quintupletsDC_->const_view().quintuplets().metadata().size();
    const unsigned int nT5ModuleBlocks = std::max<unsigned int>(nEligibleModules, 1u);
    auto cells = makeCellOffsets(queue_, grid.nCells());
    auto cellT5s_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nT5Slots);
    auto const gridFill_workDiv = cms::alpakatools::make_workdiv<Acc2D>(
        {std::min(nT5ModuleBlocks, maxGridBlocks<Acc2D>(maxGridBlockExtent_)), 1u}, {1u, 128u});

    alpaka::exec<Acc2D>(queue_,
                        gridFill_workDiv,
                        FillT5DupGrid{},
                        quintupletsDC_->const_view().quintuplets(),
                        quintupletsDC_->const_view().quintupletsOccupancy(),
                        rangesDC_->const_view(),
                        grid,
                        cells.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, cells);
    alpaka::exec<Acc2D>(queue_,
                        gridFill_workDiv,
                        FillT5DupGrid{},
                        quintupletsDC_->const_view().quintuplets(),
                        quintupletsDC_->const_view().quintupletsOccupancy(),
                        rangesDC_->const_view(),
                        grid,
                        cells.count.data(),
                        cellT5s_buf.data());
    alpaka::exec<Acc3D>(
        queue_,
        cms::alpakatools::make_workdiv<Acc3D>(
            {std::min(nT5ModuleBlocks, maxGridBlocks<Acc3D>(maxGridBlockExtent_)), 1u, 1u}, {1u, 16u, 32u}),
        RemoveDupQuintupletsBeforeTC{},
        quintupletsDC_->view().quintuplets(),
        quintupletsDC_->const_view().quintupletsOccupancy(),
        rangesDC_->const_view(),
        grid,
        cells.start.data(),
        cellT5s_buf.data());
  }

  {
    // Own scope: the buffers of this step are released before the next step allocates.
    // T5 x promoted pixel object cross-cleaning on an eta-phi grid of the pT5s and pT3s.
    const EtaPhiGrid grid(kCrossCleanT5PixelWindow);
    const unsigned int nPixelObjects = nPT5 + nPT3;
    auto cells = makeCellOffsets(queue_, grid.nCells());
    auto cellPixelObjects_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nPixelObjects);
    auto const gridFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, nPixelObjects);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelObjectGrid{},
                        pixelQuintupletsDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, cells);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelObjectGrid{},
                        pixelQuintupletsDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        cellPixelObjects_buf.data());

    auto const crossCleanT5_workDiv = cms::alpakatools::make_workdiv<Acc3D>(
        {std::min<unsigned int>(nLowerModules_, maxGridBlocks<Acc3D>(maxGridBlockExtent_)), 1, 1}, {1, 8, 32});

    alpaka::exec<Acc3D>(queue_,
                        crossCleanT5_workDiv,
                        CrossCleanT5{},
                        modules_.const_view().modules(),
                        quintupletsDC_->view().quintuplets(),
                        quintupletsDC_->const_view().quintupletsOccupancy(),
                        pixelQuintupletsDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        rangesDC_->const_view(),
                        grid,
                        cells.start.data(),
                        cellPixelObjects_buf.data());
  }

  constexpr int threadsPerBlockY = 16;
  constexpr int threadsPerBlockX = 32;
  // T4s are compacted (dense, module order) by compactQuadruplets() at the end of their stage.
  const unsigned int nT4 = quadrupletsDC_->const_view().quadruplets().metadata().size();
  auto const removeDupQuadrupletsBeforeTC_workDiv =
      makeFlatWorkDivY(maxGridBlockExtent_, nT4, threadsPerBlockY, threadsPerBlockX);

  alpaka::exec<Acc2D>(queue_,
                      removeDupQuadrupletsBeforeTC_workDiv,
                      RemoveDupQuadrupletsBeforeTC{},
                      quadrupletsDC_->view().quadruplets(),
                      rangesDC_->const_view(),
                      nT4);

  if (!no_pls_dupclean) {
    auto const checkHitspLS_workDiv = cms::alpakatools::make_workdiv<Acc2D>({max_blocks * 4, max_blocks / 4}, {16, 16});

    alpaka::exec<Acc2D>(queue_,
                        checkHitspLS_workDiv,
                        CheckHitspLS{},
                        modules_.const_view().modules(),
                        segmentsDC_->const_view().segmentsOccupancy(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelSegmentsDC_->view(),
                        true);
  }

  // Counting kernel
  auto nSurvivingTCs_dev = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, 5u);
  alpaka::memset(queue_, nSurvivingTCs_dev, 0u);

  auto const countSurvivingTCs_workDiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256);

  alpaka::exec<Acc1D>(queue_,
                      countSurvivingTCs_workDiv,
                      CountSurvivingTCs{},
                      nLowerModules_,
                      pixelQuintupletsDC_->const_view(),
                      pixelTripletsDC_->const_view(),
                      quintupletsDC_->const_view().quintuplets(),
                      quintupletsDC_->const_view().quintupletsOccupancy(),
                      quadrupletsDC_->const_view().quadruplets(),
                      quadrupletsDC_->const_view().quadrupletsOccupancy(),
                      segmentsDC_->const_view().segmentsOccupancy(),
                      lstInputDC_->const_view().pixelSeeds(),
                      pixelSegmentsDC_->const_view(),
                      rangesDC_->const_view(),
                      nSurvivingTCs_dev.data(),
                      tc_pls_triplets);

  auto nSurvivingTCs_host = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, 5u);
  alpaka::memcpy(queue_, nSurvivingTCs_host, nSurvivingTCs_dev);

  // Largest pLS hit indices for CrossCleanpLS, read back with the counts below.
  auto pixelHitKeys_dev = cms::alpakatools::make_device_buffer<PixelHitKeys>(queue_);
  alpaka::memset(queue_, pixelHitKeys_dev, 0u);
  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                      PixelHitIndexMaxKernel{},
                      nLowerModules_,
                      segmentsDC_->const_view().segmentsOccupancy(),
                      pixelSegmentsDC_->const_view(),
                      pixelHitKeys_dev.data());
  auto pixelHitKeys_host = cms::alpakatools::make_host_buffer<PixelHitKeys>(queue_);
  alpaka::memcpy(queue_, pixelHitKeys_host, pixelHitKeys_dev);
  // Objects the creation kernels found no reserved slot for (the counting kernels must be a superset).
  auto rangesView = rangesDC_->const_view();
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_host_view(nSegmentOverflows_),
                 cms::alpakatools::make_device_view(queue_, rangesView.nSegmentOverflows()));
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_host_view(nTripletOverflows_),
                 cms::alpakatools::make_device_view(queue_, rangesView.nTripletOverflows()));
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_host_view(nQuintupletOverflows_),
                 cms::alpakatools::make_device_view(queue_, rangesView.nQuintupletOverflows()));
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_host_view(nT5byMDOverflows_),
                 cms::alpakatools::make_device_view(queue_, rangesView.nT5byMDOverflows()));
  alpaka::memcpy(queue_,
                 cms::alpakatools::make_host_view(nT5CapDrops_),
                 cms::alpakatools::make_device_view(queue_, rangesView.nQuintupletCapDrops()));
  alpaka::wait(queue_);  // wait to get counts before allocation
  if (nSegmentOverflows_ + nTripletOverflows_ + nQuintupletOverflows_ > 0)
    lstWarning("Counting-kernel overflow, objects dropped: {} segments, {} triplets, {} quintuplets",
               nSegmentOverflows_,
               nTripletOverflows_,
               nQuintupletOverflows_);
  if (objectsStatistics_ && nT5byMDOverflows_ > 0)
    lstWarning("T5 by-MD list full: {} quintuplets kept but not listed for the by-MD duplicate search",
               nT5byMDOverflows_);
  if (objectsStatistics_ && nT5CapDrops_ > 0)
    lstWarning("T5 per-module cap reached: {} quintuplets dropped (fixed cap, not a counting shortfall)", nT5CapDrops_);
  if (objectsStatistics_)
    lstWarning("[CNT] overflows: {} {} {}", nSegmentOverflows_, nTripletOverflows_, nQuintupletOverflows_);

  auto const* counts = nSurvivingTCs_host.data();
  constexpr unsigned int nMaxTC = n_max_nonpixel_track_candidates + n_max_pixel_track_candidates;
  unsigned int nTotal = std::min(counts[0] + counts[1] + counts[2] + counts[3] + counts[4], nMaxTC);
  if (nTotal == 0)
    nTotal = 1;  // avoid zero-size allocation

  // TC allocation
  trackCandidatesBaseDC_.emplace(queue_, nTotal);
  trackCandidatesBaseDC_->zeroInitialise(queue_);
  trackCandidatesExtendedDC_.emplace(queue_, nTotal);
  trackCandidatesExtendedDC_->zeroInitialise(queue_);
  if (objectsStatistics_) {
    double mb = (alpaka::getExtentProduct(trackCandidatesBaseDC_->buffer()) +
                 alpaka::getExtentProduct(trackCandidatesExtendedDC_->buffer())) /
                1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] TrackCandidates: {} allocated ({:.1f} MB) [dynamic: {} pT5 + {} pT3 + {} T5 + {} T4 + {} pLS]",
               nTotal,
               mb,
               counts[0],
               counts[1],
               counts[2],
               counts[3],
               counts[4]);
  }

  auto const addpT5asTrackCandidate_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 256);

  alpaka::exec<Acc1D>(queue_,
                      addpT5asTrackCandidate_workDiv,
                      AddpT5asTrackCandidate{},
                      nLowerModules_,
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->const_view().segments(),
                      quintupletsDC_->const_view().quintuplets(),
                      pixelQuintupletsDC_->const_view(),
                      trackCandidatesBaseDC_->view(),
                      trackCandidatesExtendedDC_->view(),
                      lstInputDC_->const_view().pixelSeeds(),
                      pixelSegmentsDC_->view(),
                      rangesDC_->const_view(),
                      nTotal);

  auto const addpT3asTrackCandidates_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 512);

  alpaka::exec<Acc1D>(queue_,
                      addpT3asTrackCandidates_workDiv,
                      AddpT3asTrackCandidates{},
                      nLowerModules_,
                      pixelTripletsDC_->const_view(),
                      trackCandidatesBaseDC_->view(),
                      trackCandidatesExtendedDC_->view(),
                      lstInputDC_->const_view().pixelSeeds(),
                      rangesDC_->const_view(),
                      nTotal);

  auto const addT5asTrackCandidate_workDiv = cms::alpakatools::make_workdiv<Acc2D>({8, 10}, {8, 128});

  alpaka::exec<Acc2D>(queue_,
                      addT5asTrackCandidate_workDiv,
                      AddT5asTrackCandidate{},
                      nLowerModules_,
                      quintupletsDC_->const_view().quintuplets(),
                      quintupletsDC_->const_view().quintupletsOccupancy(),
                      trackCandidatesBaseDC_->view(),
                      trackCandidatesExtendedDC_->view(),
                      rangesDC_->const_view(),
                      nTotal);

  {
    // Own scope: the buffers of this step are released before the next step allocates.
    // CrossCleanT4 via the pT5, pT3 and T5 TCs listed by hit: at most nTCsBeforeT4, kMaxCrossCleanT4Hits each.
    const unsigned int nTCsBeforeT4 = std::min(nTotal, counts[0] + counts[1] + counts[2]);
    const unsigned int nBucketEntries = nTCsBeforeT4 * kMaxCrossCleanT4Hits;
    auto buckets = makeCellOffsets(queue_, HitBuckets::kNBuckets);
    auto bucketTCs_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nBucketEntries);
    auto bucketHits_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nBucketEntries);
    auto const bucketFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, nTCsBeforeT4);

    alpaka::exec<Acc1D>(queue_,
                        bucketFill_workDiv,
                        FillTCHitBuckets{},
                        pixelTripletsDC_->const_view(),
                        quintupletsDC_->const_view().quintuplets(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        nTCsBeforeT4,
                        buckets.count.data(),
                        static_cast<unsigned int*>(nullptr),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, buckets);
    alpaka::exec<Acc1D>(queue_,
                        bucketFill_workDiv,
                        FillTCHitBuckets{},
                        pixelTripletsDC_->const_view(),
                        quintupletsDC_->const_view().quintuplets(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        nTCsBeforeT4,
                        buckets.count.data(),
                        bucketTCs_buf.data(),
                        bucketHits_buf.data());

    // T4s (dense after compactQuadruplets) on y, their hits on x.
    constexpr unsigned int kT4sPerBlock = 16;
    alpaka::exec<Acc2D>(queue_,
                        makeFlatWorkDivY(maxGridBlockExtent_, nT4, kT4sPerBlock, Params_T4::kHits),
                        CrossCleanT4{},
                        quadrupletsDC_->view().quadruplets(),
                        pixelTripletsDC_->const_view(),
                        quintupletsDC_->const_view().quintuplets(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        nT4,
                        buckets.start.data(),
                        bucketTCs_buf.data(),
                        bucketHits_buf.data());
  }

  auto const addT4asTrackCandidate_workDiv = cms::alpakatools::make_workdiv<Acc2D>({8, 10}, {8, 128});

  alpaka::exec<Acc2D>(queue_,
                      addT4asTrackCandidate_workDiv,
                      AddT4asTrackCandidate{},
                      nLowerModules_,
                      quadrupletsDC_->view().quadruplets(),
                      quadrupletsDC_->const_view().quadrupletsOccupancy(),
                      tripletsDC_->const_view().triplets(),
                      trackCandidatesBaseDC_->view(),
                      trackCandidatesExtendedDC_->view(),
                      rangesDC_->const_view(),
                      nTotal);

  {
    // Own scope: the buffers of this step are released before the next step allocates.
    // CrossCleanpLS: hit-key bits of the pLS of the pT3/pT5 TCs and one eta-phi grid of the T5/pT3/pT5 TCs.
    PixelHitKeys const hitKeys = *pixelHitKeys_host.data();
    auto hitKeyBits_buf = cms::alpakatools::make_device_buffer<uint32_t[]>(
        queue_, cms::alpakatools::divide_up_by(hitKeys.nKeys(), kHitKeyWordBits));
    alpaka::memset(queue_, hitKeyBits_buf, 0u);
    const EtaPhiGrid grid(std::sqrt(std::max(kCrossCleanpLST5DR2, kCrossCleanpLSPixelDR2)));
    auto cells = makeCellOffsets(queue_, grid.nCells());
    auto cellTCs_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTotal);
    auto const gridFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, nTotal);

    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillCrossCleanGrid{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelSegmentsDC_->const_view(),
                        quintupletsDC_->const_view().quintuplets(),
                        grid,
                        hitKeys,
                        hitKeyBits_buf.data(),
                        cells.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, cells);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillCrossCleanGrid{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelSegmentsDC_->const_view(),
                        quintupletsDC_->const_view().quintuplets(),
                        grid,
                        hitKeys,
                        hitKeyBits_buf.data(),
                        cells.count.data(),
                        cellTCs_buf.data());

    alpaka::exec<Acc1D>(queue_,
                        cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256),
                        CrossCleanpLS{},
                        modules_.const_view().modules(),
                        rangesDC_->const_view(),
                        pixelTripletsDC_->const_view(),
                        trackCandidatesBaseDC_->const_view(),
                        trackCandidatesExtendedDC_->const_view(),
                        segmentsDC_->const_view().segmentsOccupancy(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelSegmentsDC_->view(),
                        quintupletsDC_->const_view().quintuplets(),
                        grid,
                        hitKeys,
                        hitKeyBits_buf.data(),
                        cells.start.data(),
                        cellTCs_buf.data());
  }

  auto const addpLSasTrackCandidate_workDiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 384);

  alpaka::exec<Acc1D>(queue_,
                      addpLSasTrackCandidate_workDiv,
                      AddpLSasTrackCandidate{},
                      nLowerModules_,
                      trackCandidatesBaseDC_->view(),
                      trackCandidatesExtendedDC_->view(),
                      segmentsDC_->const_view().segmentsOccupancy(),
                      lstInputDC_->const_view().pixelSeeds(),
                      pixelSegmentsDC_->const_view(),
                      tc_pls_triplets,
                      nTotal);

  // Check if either n_max_pixel_track_candidates or n_max_nonpixel_track_candidates was reached
  auto nTrackCanTotalHost_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  alpaka::memcpy(queue_,
                 nTrackCanTotalHost_buf,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesBaseDC_)->nTrackCandidates()));
  alpaka::wait(queue_);  // wait to get the value before using it

  auto nTrackCandidatesTotal = *nTrackCanTotalHost_buf.data();
  if (nTrackCandidatesTotal > nMaxTC) {
    lstWarning(
        "\
        ****************************************************************************************************\n\
        * Track candidates were possibly truncated.                                                        *\n\
        * The dynamically allocated TC buffer was fully used.                                              *\n\
        * Run the code with the WARNINGS flag activated for more details.                                  *\n\
        ****************************************************************************************************");
  }
}

void LSTEvent::createPixelTriplets() {
  SegmentsOccupancy segmentsOccupancy = segmentsDC_->view().segmentsOccupancy();
  PixelSeedsConst pixelSeeds = lstInputDC_->const_view().pixelSeeds();

  auto superbins_buf = cms::alpakatools::make_host_buffer<int[]>(queue_, pixelSize_);
  auto pixelTypes_buf = cms::alpakatools::make_host_buffer<PixelType[]>(queue_, pixelSize_);

  alpaka::memcpy(queue_, superbins_buf, cms::alpakatools::make_device_view(queue_, pixelSeeds.superbin(), pixelSize_));
  alpaka::memcpy(
      queue_, pixelTypes_buf, cms::alpakatools::make_device_view(queue_, pixelSeeds.pixelType(), pixelSize_));
  auto const* superbins = superbins_buf.data();
  auto const* pixelTypes = pixelTypes_buf.data();

  unsigned int nInnerSegments;
  auto nInnerSegments_src_view = cms::alpakatools::make_host_view(nInnerSegments);

  // Create a sub-view for the device buffer
  auto dev_view_nSegments = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.nSegments()[nLowerModules_]);

  alpaka::memcpy(queue_, nInnerSegments_src_view, dev_view_nSegments);
  alpaka::wait(queue_);  // wait to get nInnerSegments (also superbins and pixelTypes) before using
  if (!pixelTripletsDC_) {
    pixelTripletsDC_.emplace(queue_, n_max_pixel_triplets);
    auto nPixelTriplets_view = cms::alpakatools::make_device_view(queue_, (*pixelTripletsDC_)->nPixelTriplets());
    alpaka::memset(queue_, nPixelTriplets_view, 0u);
    auto totOccupancyPixelTriplets_view =
        cms::alpakatools::make_device_view(queue_, (*pixelTripletsDC_)->totOccupancyPixelTriplets());
    alpaka::memset(queue_, totOccupancyPixelTriplets_view, 0u);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(pixelTripletsDC_->buffer()) / 1e6;
      trackTransientMB(mb);  // shrunk to the produced pT3s by compactPixelTriplets
      lstWarning("[MEM-loose] PixelTriplets: {} allocated ({:.1f} MB) [fixed]", n_max_pixel_triplets, mb);
    }
  }

  auto connectedPixelSize_host_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelIndex_host_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelSize_dev_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelIndex_dev_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nInnerSegments);

  unsigned int* connectedPixelSize_host = connectedPixelSize_host_buf.data();
  unsigned int* connectedPixelIndex_host = connectedPixelIndex_host_buf.data();

  int pixelIndexOffsetPos =
      pixelMapping_.connectedPixelsIndex[size_superbins - 1] + pixelMapping_.connectedPixelsSizes[size_superbins - 1];
  int pixelIndexOffsetNeg = pixelMapping_.connectedPixelsIndexPos[size_superbins - 1] +
                            pixelMapping_.connectedPixelsSizesPos[size_superbins - 1] + pixelIndexOffsetPos;

  // TODO: check if a map/reduction to just eligible pLSs would speed up the kernel
  // the current selection still leaves a significant fraction of unmatchable pLSs
  for (unsigned int i = 0; i < nInnerSegments; i++) {  // loop over # pLS
    PixelType pixelType = pixelTypes[i];               // Get pixel type for this pLS
    int superbin = superbins[i];                       // Get superbin for this pixel
    if ((superbin < 0) or (superbin >= (int)size_superbins) or
        ((pixelType != PixelType::kHighPt) and (pixelType != PixelType::kLowPtPosCurv) and
         (pixelType != PixelType::kLowPtNegCurv))) {
      connectedPixelSize_host[i] = 0;
      connectedPixelIndex_host[i] = 0;
      continue;
    }

    // Used pixel type to select correct size-index arrays
    switch (pixelType) {
      case PixelType::kInvalid:
        break;
      case PixelType::kHighPt:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizes[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndex[superbin];
        break;
      case PixelType::kLowPtPosCurv:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizesPos[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndexPos[superbin] + pixelIndexOffsetPos;
        break;
      case PixelType::kLowPtNegCurv:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizesNeg[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndexNeg[superbin] + pixelIndexOffsetNeg;
        break;
    }
  }

  alpaka::memcpy(queue_, connectedPixelSize_dev_buf, connectedPixelSize_host_buf, nInnerSegments);
  alpaka::memcpy(queue_, connectedPixelIndex_dev_buf, connectedPixelIndex_host_buf, nInnerSegments);

  auto const createPixelTripletsFromMap_workDiv =
      cms::alpakatools::make_workdiv<Acc3D>({4096, 16 /* above median of connected modules*/, 1}, {4, 1, 32});

  alpaka::exec<Acc3D>(queue_,
                      createPixelTripletsFromMap_workDiv,
                      CreatePixelTripletsFromMap{},
                      modules_.const_view().modules(),
                      modules_.const_view().modulesPixel(),
                      rangesDC_->const_view(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->const_view().segments(),
                      lstInputDC_->const_view().pixelSeeds(),
                      pixelSegmentsDC_->const_view(),
                      tripletsDC_->view().triplets(),
                      tripletsDC_->const_view().tripletsOccupancy(),
                      pixelTripletsDC_->view(),
                      connectedPixelSize_dev_buf.data(),
                      connectedPixelIndex_dev_buf.data(),
                      nInnerSegments,
                      ptCut_);

#ifdef WARNINGS
  auto nPixelTriplets_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(
      queue_, nPixelTriplets_buf, cms::alpakatools::make_device_view(queue_, (*pixelTripletsDC_)->nPixelTriplets()));
  alpaka::wait(queue_);  // wait to get the value before using it

  std::cout << "number of pixel triplets = " << *nPixelTriplets_buf.data() << std::endl;
#endif

  //pT3s can be cleaned here because they're not used in making pT5s!
  {
    // Own scope: the buffers of this step are released before the compaction allocates.
    // Candidate duplicates through the T3 hits (count, scan, fill buckets), then the pairwise test.
    auto buckets = makeCellOffsets(queue_, HitBuckets::kNBuckets);
    auto bucketPT3s_buf =
        cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, n_max_pixel_triplets * Params_T3::kHits);
    auto const bucketFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, n_max_pixel_triplets);

    alpaka::exec<Acc1D>(queue_,
                        bucketFill_workDiv,
                        FillPixelTripletHitBuckets{},
                        pixelTripletsDC_->const_view(),
                        buckets.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, buckets);
    alpaka::exec<Acc1D>(queue_,
                        bucketFill_workDiv,
                        FillPixelTripletHitBuckets{},
                        pixelTripletsDC_->const_view(),
                        buckets.count.data(),
                        bucketPT3s_buf.data());
    // pT3s on y, the pT3s listed under their T3 hits on x.
    constexpr unsigned int kPT3sPerBlock = 4;
    constexpr unsigned int kBucketPT3Threads = 32;
    alpaka::exec<Acc2D>(queue_,
                        makeFlatWorkDivY(maxGridBlockExtent_, n_max_pixel_triplets, kPT3sPerBlock, kBucketPT3Threads),
                        RemoveDupPixelTripletsFromMap{},
                        pixelTripletsDC_->view(),
                        buckets.start.data(),
                        bucketPT3s_buf.data());
  }

  compactPixelTriplets(queue_);
}

void LSTEvent::createQuintuplets() {
  // per-MD T5 counters and T5-by-MD ranges, OT MDs only (the pixel MDs follow the OT ones)
  miniDoubletsT5BuildDC_.emplace(queue_, nTotalMDsOT_, nTotalMDsOT_, nTotalMDsOT_);
  if (objectsStatistics_) {
    double mb = alpaka::getExtentProduct(miniDoubletsT5BuildDC_->buffer()) / 1e6;
    trackAllocatedMB(mb);
    lstWarning("[MEM] MiniDoubletsT5Build: {} allocated ({:.1f} MB)", nTotalMDsOT_, mb);
  }

  // LS-on-T3 lists by MD: the candidate outer LS1s of the inner T3s ending at each MD (transient, this stage only).
  auto nLSonT3ByMD_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTotalMDsOT_);
  alpaka::memset(queue_, nLSonT3ByMD_buf, 0u);
  auto offsetLSonT3ByMD_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTotalMDsOT_);
  auto indexLSonT3_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTotalSegmentsOT_);
  alpaka::exec<Acc1D>(queue_,
                      cms::alpakatools::make_workdiv<Acc1D>(nLowerModules_, 128),
                      FillSegmentsByInnerMD{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      segmentsDC_->const_view().segments(),
                      segmentsDC_->const_view().segmentsOccupancy(),
                      rangesDC_->const_view(),
                      tripletsDC_->const_view().tripletsOccupancy().nTriplets().data(),
                      tripletsListRangesDC_->const_view().tripletsRangesBySegment().n().data(),
                      nLSonT3ByMD_buf.data(),
                      offsetLSonT3ByMD_buf.data(),
                      indexLSonT3_buf.data(),
                      static_cast<uint16_t*>(nullptr));

  // The counting kernel takes tiles of kT5TileInnerT3s inner T3 slots, one block per tile (in triplet order on the
  // serial backend, the T5 slot order of a module).
  const unsigned int nTripletSlots = tripletsDC_->const_view().triplets().metadata().size();
  const unsigned int nT5Tiles = std::max(cms::alpakatools::divide_up_by(nTripletSlots, kT5TileInnerT3s), 1u);
  auto const countT5_workDiv = cms::alpakatools::make_workdiv<Acc1D>(nT5Tiles, kT5BlockThreads);

  // Counting-kernel buffers (transient, this stage only): the outer LS2 cut decisions per segment (see
  // passInnerT3OuterLS2CutsCached; valid for both counting runs), the T5 count per module and the selected-pair count.
  auto outerLS2PassCache_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTotalSegmentsOT_);
  alpaka::memset(queue_, outerLS2PassCache_buf, 0xFF);
  auto moduleT5Count_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nLowerModules_);
  auto nSelected_d = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, 1u);
  double countingMB = 0;
  if (objectsStatistics_) {
    // Transient: live until the end of this function, not added to the allocated total.
    countingMB = (alpaka::getExtentProduct(nLSonT3ByMD_buf) + alpaka::getExtentProduct(offsetLSonT3ByMD_buf) +
                  alpaka::getExtentProduct(indexLSonT3_buf) + alpaka::getExtentProduct(outerLS2PassCache_buf) +
                  alpaka::getExtentProduct(moduleT5Count_buf)) *
                 sizeof(unsigned int) / 1e6;
    trackTransientMB(countingMB);
    lstWarning("[MEM] (transient) T5 counting buffers: {:.1f} MB", countingMB);
  }

  // Values read back after counting: each host buffer next to its device source.
  auto rangesOccupancy = rangesDC_->const_view();
  auto nTotalQuintuplets_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTotalQuintuplets_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalQuints());
  auto nTotalQuintuplets0_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTotalQuintuplets0_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalQuintsByMD0());
  auto nTotalQuintuplets1_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTotalQuintuplets1_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalQuintsByMD1());
  auto nSelected_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, 1u);

  // The counting kernel selects each pair once and records the selected pairs (transient, this stage only). The list
  // is sized above the usual number of selected pairs; a larger list and a second run are needed only when it fills.
  unsigned int estimatedT5Capacity = std::max(nTripletSlots / 4, 1024u);
  auto countQuintuplets = [&](unsigned int capacity) {
    auto selectedTripletIndices_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, 2 * capacity);
    auto selectedBridgeRadius_buf = cms::alpakatools::make_device_buffer<float[]>(queue_, capacity);
    auto selectedDnnScore_buf = cms::alpakatools::make_device_buffer<float[]>(queue_, capacity);
    auto t5Counts = miniDoubletsT5BuildDC_->view().t5Counts();
    auto connT50View = cms::alpakatools::make_device_view(queue_, t5Counts.connectedT5s0Max());
    alpaka::memset(queue_, connT50View, 0u);
    auto connT51View = cms::alpakatools::make_device_view(queue_, t5Counts.connectedT5s1Max());
    alpaka::memset(queue_, connT51View, 0u);
    alpaka::memset(queue_, moduleT5Count_buf, 0u);
    alpaka::memset(queue_, nSelected_d, 0u);
    alpaka::exec<Acc1D>(queue_,
                        countT5_workDiv,
                        CountTripletConnections{},
                        modules_.const_view().modules(),
                        miniDoubletsDC_->const_view().miniDoublets(),
                        t5Counts,
                        segmentsDC_->const_view().segments(),
                        tripletsDC_->const_view().triplets(),
                        tripletsDC_->const_view().tripletsBySegment(),
                        tripletsListRangesDC_->const_view().tripletsRangesBySegment(),
                        tripletsListRangesDC_->const_view().tripletCountsByMD(),
                        miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                        nLSonT3ByMD_buf.data(),
                        offsetLSonT3ByMD_buf.data(),
                        indexLSonT3_buf.data(),
                        nTripletSlots,
                        ptCut_,
                        outerLS2PassCache_buf.data(),
                        moduleT5Count_buf.data(),
                        SelectedT5Pairs{nSelected_d.data(),
                                        capacity,
                                        selectedTripletIndices_buf.data(),
                                        selectedBridgeRadius_buf.data(),
                                        selectedDnnScore_buf.data()});

    alpaka::exec<Acc1D>(queue_,
                        cms::alpakatools::make_workdiv<Acc1D>(1, 1024),
                        CreateEligibleModulesListForQuintuplets{},
                        modules_.const_view().modules(),
                        tripletsDC_->const_view().tripletsOccupancy(),
                        rangesDC_->view(),
                        moduleT5Count_buf.data());

    // SetQuintupletRangesByMD accumulates the T5-by-MD totals.
    auto nTotalQuintsByMD0_view =
        cms::alpakatools::make_device_view(queue_, &rangesDC_->view().nTotalQuintsByMD0(), 1u);
    alpaka::memset(queue_, nTotalQuintsByMD0_view, 0u);
    auto nTotalQuintsByMD1_view =
        cms::alpakatools::make_device_view(queue_, &rangesDC_->view().nTotalQuintsByMD1(), 1u);
    alpaka::memset(queue_, nTotalQuintsByMD1_view, 0u);
    alpaka::exec<Acc1D>(
        queue_,
        cms::alpakatools::make_workdiv<Acc1D>(std::max(cms::alpakatools::divide_up_by(nTotalMDsOT_, 256u), 1u), 256),
        SetQuintupletRangesByMD{},
        nTotalMDsOT_,
        miniDoubletsT5BuildDC_->const_view().t5Counts(),
        miniDoubletsT5BuildDC_->view().quintupletsRangesByMD0(),
        miniDoubletsT5BuildDC_->view().quintupletsRangesByMD1(),
        rangesDC_->view());

    alpaka::memcpy(queue_, nTotalQuintuplets_buf, nTotalQuintuplets_view_d);
    alpaka::memcpy(queue_, nTotalQuintuplets0_buf, nTotalQuintuplets0_view_d);
    alpaka::memcpy(queue_, nTotalQuintuplets1_buf, nTotalQuintuplets1_view_d);
    alpaka::memcpy(queue_, nSelected_buf, nSelected_d);
    alpaka::wait(queue_);  // wait for the values before using them
    return std::make_tuple(selectedTripletIndices_buf, selectedBridgeRadius_buf, selectedDnnScore_buf);
  };
  auto selected = countQuintuplets(estimatedT5Capacity);
  if (*nSelected_buf.data() > estimatedT5Capacity) {
    if (objectsStatistics_)
      lstWarning(
          "T5 counting re-run: {} selected pairs, estimated capacity {}", *nSelected_buf.data(), estimatedT5Capacity);
    // Headroom: on the parallel backends the selection of a module at the T5 cap can differ between the two runs.
    estimatedT5Capacity = *nSelected_buf.data() + *nSelected_buf.data() / 8;
    selected = countQuintuplets(estimatedT5Capacity);
  }
  auto& [selectedTripletIndices_buf, selectedBridgeRadius_buf, selectedDnnScore_buf] = selected;
  const unsigned int nSelected = std::min(*nSelected_buf.data(), estimatedT5Capacity);
  if (*nSelected_buf.data() > estimatedT5Capacity)
    lstWarning("Counting-kernel overflow, objects dropped: {} quintuplets (selected-pair list full)",
               *nSelected_buf.data() - estimatedT5Capacity);
  double selectedMB = 0;
  if (objectsStatistics_) {
    selectedMB = (2 * sizeof(unsigned int) + 2 * sizeof(float)) * estimatedT5Capacity / 1e6;
    trackTransientMB(selectedMB);
    lstWarning("[MEM] (transient) T5 selected pairs: {} slots ({:.1f} MB), {} selected, {} triplets",
               estimatedT5Capacity,
               selectedMB,
               nSelected,
               nTripletSlots);
  }

  auto nTotalQuintuplets = *nTotalQuintuplets_buf.data();
  auto nTotalQuintuplets0 = *nTotalQuintuplets0_buf.data();
  auto nTotalQuintuplets1 = *nTotalQuintuplets1_buf.data();

  // The counting kernel counts every selected pair, so the quintuplets are allocated at their exact size and written
  // directly from the selected-pair list.
  if (!quintupletsDC_) {
    quintupletsDC_.emplace(queue_, nTotalQuintuplets, nLowerModules_);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(quintupletsDC_->buffer()) / 1e6;
      trackAllocatedMB(mb);
      lstWarning("[MEM] Quintuplets: {} allocated ({:.1f} MB)", nTotalQuintuplets, mb);
    }
  }
  auto quintupletsOccupancy = quintupletsDC_->view().quintupletsOccupancy();
  auto nQuintuplets_view = cms::alpakatools::make_device_view(queue_, quintupletsOccupancy.nQuintuplets());
  alpaka::memset(queue_, nQuintuplets_view, 0u);
  auto totOccupancyQuintuplets_view =
      cms::alpakatools::make_device_view(queue_, quintupletsOccupancy.totOccupancyQuintuplets());
  alpaka::memset(queue_, totOccupancyQuintuplets_view, 0u);

  // By-MD lists of the quintuplets for the duplicate searches below (transient, this stage only). Their sizes can
  // differ from nTotalQuintuplets due to truncation.
  QuintupletsByMDDeviceCollection quintupletsByMDDC(queue_, nTotalQuintuplets0, nTotalQuintuplets1);
  double byMDMB = 0;
  if (objectsStatistics_) {
    byMDMB = alpaka::getExtentProduct(quintupletsByMDDC.buffer()) / 1e6;
    trackTransientMB(byMDMB);  // live until the end of this function, not added to the allocated total
    lstWarning(
        "[MEM-loose] QuintupletsByMD: {} + {} allocated ({:.1f} MB)", nTotalQuintuplets0, nTotalQuintuplets1, byMDMB);
  }

  if (nSelected > 0) {
    for (bool densePass : {true, false}) {
      alpaka::exec<Acc1D>(queue_,
                          cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nSelected, 256u), 256),
                          AddSelectedQuintuplets{},
                          modules_.const_view().modules(),
                          miniDoubletsDC_->const_view().miniDoublets(),
                          miniDoubletsT5BuildDC_->const_view().t5Counts(),
                          segmentsDC_->const_view().segments(),
                          tripletsDC_->view().triplets(),
                          tripletsDC_->const_view().tripletsOccupancy(),
                          quintupletsDC_->view().quintuplets(),
                          quintupletsOccupancy,
                          quintupletsByMDDC.view().quintupletsByMD0(),
                          quintupletsByMDDC.view().quintupletsByMD1(),
                          miniDoubletsT5BuildDC_->view().quintupletsRangesByMD0(),
                          miniDoubletsT5BuildDC_->view().quintupletsRangesByMD1(),
                          rangesDC_->view(),
                          SelectedT5Pairs{nSelected_d.data(),
                                          estimatedT5Capacity,
                                          selectedTripletIndices_buf.data(),
                                          selectedBridgeRadius_buf.data(),
                                          selectedDnnScore_buf.data()},
                          nSelected,
#ifdef CUT_VALUE_DEBUG
                          miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                          tripletsListRangesDC_->const_view().tripletCountsByMD(),
                          ptCut_,
#endif
                          densePass);
    }
  }

  if (nTotalQuintuplets > 0) {
    auto const extendT5_workDiv = cms::alpakatools::make_workdiv<Acc1D>(nTotalQuintuplets, 32);

    alpaka::exec<Acc1D>(queue_,
                        extendT5_workDiv,
                        ExtendT5FromDupT5ByMD{},
                        quintupletsDC_->view().quintuplets(),
                        quintupletsDC_->const_view().quintupletsOccupancy(),
                        miniDoubletsT5BuildDC_->const_view().quintupletsRangesByMD0(),
                        quintupletsByMDDC.const_view().quintupletsByMD0(),
                        miniDoubletsT5BuildDC_->const_view().quintupletsRangesByMD1(),
                        quintupletsByMDDC.const_view().quintupletsByMD1(),
                        tripletsDC_->const_view().triplets(),
                        segmentsDC_->const_view().segments());
  }

  // Last reader of the per-MD T5 counters and T5-by-MD ranges.
  releaseDeviceCollection(miniDoubletsT5BuildDC_);

  auto const removeDupQuintupletsAfterBuild_workDiv =
      cms::alpakatools::make_workdiv<Acc3D>({max_blocks, 1, 1}, {1, 16, 16});

  alpaka::exec<Acc3D>(queue_,
                      removeDupQuintupletsAfterBuild_workDiv,
                      RemoveDupQuintupletsAfterBuild{},
                      modules_.const_view().modules(),
                      quintupletsDC_->view().quintuplets(),
                      quintupletsDC_->const_view().quintupletsOccupancy(),
                      rangesDC_->const_view());

  if (objectsStatistics_) {
    memoryLiveMB_ -= byMDMB + countingMB + selectedMB;
    addQuintupletsToEventExplicit();
  }
}

void LSTEvent::pixelLineSegmentCleaning(bool no_pls_dupclean) {
  if (!no_pls_dupclean) {
    auto const checkHitspLS_workDiv = cms::alpakatools::make_workdiv<Acc2D>({max_blocks * 4, max_blocks / 4}, {16, 16});

    alpaka::exec<Acc2D>(queue_,
                        checkHitspLS_workDiv,
                        CheckHitspLS{},
                        modules_.const_view().modules(),
                        segmentsDC_->const_view().segmentsOccupancy(),
                        lstInputDC_->const_view().pixelSeeds(),
                        pixelSegmentsDC_->view(),
                        false);
  }
}

void LSTEvent::createPixelQuintuplets() {
  SegmentsOccupancy segmentsOccupancy = segmentsDC_->view().segmentsOccupancy();
  PixelSeedsConst pixelSeeds = lstInputDC_->const_view().pixelSeeds();

  auto superbins_buf = cms::alpakatools::make_host_buffer<int[]>(queue_, pixelSize_);
  auto pixelTypes_buf = cms::alpakatools::make_host_buffer<PixelType[]>(queue_, pixelSize_);

  alpaka::memcpy(queue_, superbins_buf, cms::alpakatools::make_device_view(queue_, pixelSeeds.superbin(), pixelSize_));
  alpaka::memcpy(
      queue_, pixelTypes_buf, cms::alpakatools::make_device_view(queue_, pixelSeeds.pixelType(), pixelSize_));
  auto const* superbins = superbins_buf.data();
  auto const* pixelTypes = pixelTypes_buf.data();

  unsigned int nInnerSegments;
  auto nInnerSegments_src_view = cms::alpakatools::make_host_view(nInnerSegments);

  // Create a sub-view for the device buffer
  unsigned int totalModules = nLowerModules_ + 1;
  auto dev_view_nSegments_buf = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.nSegments(), totalModules);
  auto dev_view_nSegments = cms::alpakatools::make_device_view(queue_, segmentsOccupancy.nSegments()[nLowerModules_]);

  alpaka::memcpy(queue_, nInnerSegments_src_view, dev_view_nSegments);
  alpaka::wait(queue_);  // wait to get nInnerSegments (also superbins and pixelTypes) before using
  if (!pixelQuintupletsDC_) {
    pixelQuintupletsDC_.emplace(queue_, n_max_pixel_quintuplets);
    auto nPixelQuintuplets_view =
        cms::alpakatools::make_device_view(queue_, (*pixelQuintupletsDC_)->nPixelQuintuplets());
    alpaka::memset(queue_, nPixelQuintuplets_view, 0u);
    auto totOccupancyPixelQuintuplets_view =
        cms::alpakatools::make_device_view(queue_, (*pixelQuintupletsDC_)->totOccupancyPixelQuintuplets());
    alpaka::memset(queue_, totOccupancyPixelQuintuplets_view, 0u);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(pixelQuintupletsDC_->buffer()) / 1e6;
      trackTransientMB(mb);  // shrunk to the produced pT5s by compactPixelQuintuplets
      lstWarning("[MEM-loose] PixelQuintuplets: {} allocated ({:.1f} MB) [fixed]", n_max_pixel_quintuplets, mb);
    }
  }

  auto connectedPixelSize_host_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelIndex_host_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelSize_dev_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nInnerSegments);
  auto connectedPixelIndex_dev_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nInnerSegments);

  auto* connectedPixelSize_host = connectedPixelSize_host_buf.data();
  auto* connectedPixelIndex_host = connectedPixelIndex_host_buf.data();

  int pixelIndexOffsetPos = pixelMapping_.connectedPixelsIndex[::size_superbins - 1] +
                            pixelMapping_.connectedPixelsSizes[::size_superbins - 1];
  int pixelIndexOffsetNeg = pixelMapping_.connectedPixelsIndexPos[::size_superbins - 1] +
                            pixelMapping_.connectedPixelsSizesPos[::size_superbins - 1] + pixelIndexOffsetPos;

  // Loop over # pLS
  for (unsigned int i = 0; i < nInnerSegments; i++) {
    PixelType pixelType = pixelTypes[i];  // Get pixel type for this pLS
    int superbin = superbins[i];          // Get superbin for this pixel
    if ((superbin < 0) or (superbin >= (int)size_superbins) or
        ((pixelType != PixelType::kHighPt) and (pixelType != PixelType::kLowPtPosCurv) and
         (pixelType != PixelType::kLowPtNegCurv))) {
      connectedPixelSize_host[i] = 0;
      connectedPixelIndex_host[i] = 0;
      continue;
    }

    // Used pixel type to select correct size-index arrays
    switch (pixelType) {
      case PixelType::kInvalid:
        break;
      case PixelType::kHighPt:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizes[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndex[superbin];
        break;
      case PixelType::kLowPtPosCurv:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizesPos[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndexPos[superbin] + pixelIndexOffsetPos;
        break;
      case PixelType::kLowPtNegCurv:
        // number of connected modules to this pixel
        connectedPixelSize_host[i] = pixelMapping_.connectedPixelsSizesNeg[superbin];
        // index to get start of connected modules for this superbin in map
        connectedPixelIndex_host[i] = pixelMapping_.connectedPixelsIndexNeg[superbin] + pixelIndexOffsetNeg;
        break;
    }
  }

  alpaka::memcpy(queue_, connectedPixelSize_dev_buf, connectedPixelSize_host_buf, nInnerSegments);
  alpaka::memcpy(queue_, connectedPixelIndex_dev_buf, connectedPixelIndex_host_buf, nInnerSegments);

  auto const createPixelQuintupletsFromMap_workDiv =
      cms::alpakatools::make_workdiv<Acc3D>({max_blocks, 16, 1}, {16, 1, 16});

  alpaka::exec<Acc3D>(queue_,
                      createPixelQuintupletsFromMap_workDiv,
                      CreatePixelQuintupletsFromMap{},
                      modules_.const_view().modules(),
                      modules_.const_view().modulesPixel(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->const_view().segments(),
                      lstInputDC_->const_view().pixelSeeds(),
                      pixelSegmentsDC_->const_view(),
                      tripletsDC_->const_view().triplets(),
                      quintupletsDC_->const_view().quintuplets(),
                      quintupletsDC_->const_view().quintupletsOccupancy(),
                      pixelQuintupletsDC_->view(),
                      connectedPixelSize_dev_buf.data(),
                      connectedPixelIndex_dev_buf.data(),
                      nInnerSegments,
                      rangesDC_->const_view(),
                      ptCut_);

  {
    // Own scope: the buffers of this step are released before the compaction allocates.
    // pT5 duplicate removal on an eta-phi grid: count -> scan -> fill, then 3x3 cells per pT5.
    const EtaPhiGrid grid(kPT5DupWindow);
    auto cells = makeCellOffsets(queue_, grid.nCells());
    auto cellPT5s_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, n_max_pixel_quintuplets);
    auto const gridFill_workDiv = makeCellFillWorkDiv(maxGridBlockExtent_, n_max_pixel_quintuplets);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelQuintupletGrid{},
                        pixelQuintupletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        static_cast<unsigned int*>(nullptr));
    scanCellCounts(queue_, cells);
    alpaka::exec<Acc1D>(queue_,
                        gridFill_workDiv,
                        FillPixelQuintupletGrid{},
                        pixelQuintupletsDC_->const_view(),
                        grid,
                        cells.count.data(),
                        cellPT5s_buf.data());

    // pT5s on y, the pT5s of their neighbouring cells on x.
    constexpr unsigned int kPT5sPerBlock = 2;
    constexpr unsigned int kNeighbourPT5Threads = 64;
    alpaka::exec<Acc2D>(
        queue_,
        makeFlatWorkDivY(maxGridBlockExtent_, n_max_pixel_quintuplets, kPT5sPerBlock, kNeighbourPT5Threads),
        RemoveDupPixelQuintupletsFromMap{},
        miniDoubletsDC_->const_view().miniDoublets(),
        segmentsDC_->const_view().segments(),
        quintupletsDC_->const_view().quintuplets(),
        pixelQuintupletsDC_->view(),
        grid,
        cells.start.data(),
        cellPT5s_buf.data());
  }

  auto const setPartOfPT5_workDiv = cms::alpakatools::make_workdiv<Acc1D>(max_blocks, 256);
  alpaka::exec<Acc1D>(queue_,
                      setPartOfPT5_workDiv,
                      SetPartOfPT5{},
                      nLowerModules_,
                      pixelQuintupletsDC_->const_view(),
                      quintupletsDC_->view().quintuplets(),
                      tripletsDC_->view().triplets(),
                      pixelSegmentsDC_->view(),
                      rangesDC_->const_view());

#ifdef WARNINGS
  auto nPixelQuintuplets_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nPixelQuintuplets_buf,
                 cms::alpakatools::make_device_view(queue_, (*pixelQuintupletsDC_)->nPixelQuintuplets()));
  alpaka::wait(queue_);  // wait to get the value before using it

  std::cout << "number of pixel quintuplets = " << *nPixelQuintuplets_buf.data() << std::endl;
#endif

  compactPixelQuintuplets(queue_);
}

void LSTEvent::createQuadruplets() {
  // Per-triplet T4 counter (count -> create), live only in this stage.
  const unsigned int nTripletSlots = tripletsDC_->const_view().triplets().metadata().size();
  auto t3ConnectedLSMax_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nTripletSlots);
  alpaka::memset(queue_, t3ConnectedLSMax_buf, 0u);
  // Per-module sum of the per-triplet counters, accumulated by the counting kernel.
  auto moduleT4Max_buf = cms::alpakatools::make_device_buffer<unsigned int[]>(queue_, nLowerModules_);
  alpaka::memset(queue_, moduleT4Max_buf, 0u);
  // Dense-pair decisions of the counting kernel (count -> create), live only in this stage.
  auto t4PassMask_buf = cms::alpakatools::make_device_buffer<T4PassMaskType[]>(queue_, nTripletSlots);
  alpaka::memset(queue_, t4PassMask_buf, 0u);
  float t4CountingMB = 0;
  if (objectsStatistics_) {
    t4CountingMB = bufferMB(t3ConnectedLSMax_buf) + bufferMB(moduleT4Max_buf) + bufferMB(t4PassMask_buf);
    trackTransientMB(t4CountingMB);
    lstWarning("[MEM] (transient) T4 counting buffers: {} triplets ({:.1f} MB)", nTripletSlots, t4CountingMB);
  }

  // Flat over the inner triplets (not one module per block), so dense jet modules spread over the whole device. Block
  // shape: inner triplets in y, their outer triplets over x (tuning values; the kernels use no warp-level operations).
  constexpr unsigned int kT4InnerTripletsPerBlock = 8;
  constexpr unsigned int kT4OuterTripletThreads = 16;
  auto const t4InnerTriplets_workDiv =
      makeFlatWorkDivY(maxGridBlockExtent_, nTripletSlots, kT4InnerTripletsPerBlock, kT4OuterTripletThreads);

  alpaka::exec<Acc2D>(queue_,
                      t4InnerTriplets_workDiv,
                      CountTripletLSConnections{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->const_view().segments(),
                      tripletsDC_->view().triplets(),
                      tripletsDC_->const_view().tripletsOccupancy(),
                      tripletsDC_->const_view().tripletsBySegment(),
                      tripletsListRangesDC_->const_view().tripletsRangesBySegment(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      tripletsListRangesDC_->const_view().tripletCountsByMD(),
                      ptCut_,
                      t3ConnectedLSMax_buf.data(),
                      moduleT4Max_buf.data(),
                      t4PassMask_buf.data(),
                      nTripletSlots);

  auto const createEligibleModulesListForQuadruplets_workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 1024);

  alpaka::exec<Acc1D>(queue_,
                      createEligibleModulesListForQuadruplets_workDiv,
                      CreateEligibleModulesListForQuadruplets{},
                      modules_.const_view().modules(),
                      tripletsDC_->const_view().tripletsOccupancy(),
                      rangesDC_->view(),
                      moduleT4Max_buf.data());

  auto nEligibleT4Modules_buf = cms::alpakatools::make_host_buffer<uint16_t>(queue_);
  auto nTotalQuadruplets_buf = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto rangesOccupancy = rangesDC_->view();
  auto nEligibleT4Modules_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nEligibleT4Modules());
  auto nTotalQuadruplets_view_d = cms::alpakatools::make_device_view(queue_, rangesOccupancy.nTotalQuads());
  alpaka::memcpy(queue_, nEligibleT4Modules_buf, nEligibleT4Modules_view_d);
  alpaka::memcpy(queue_, nTotalQuadruplets_buf, nTotalQuadruplets_view_d);
  alpaka::wait(queue_);  // wait for the values before using them

  auto nEligibleT4Modules = *nEligibleT4Modules_buf.data();
  auto nTotalQuadruplets = *nTotalQuadruplets_buf.data();

  if (!quadrupletsDC_) {
    quadrupletsDC_.emplace(queue_, nTotalQuadruplets, nLowerModules_);
    if (objectsStatistics_) {
      double mb = alpaka::getExtentProduct(quadrupletsDC_->buffer()) / 1e6;
      trackTransientMB(mb);  // shrunk to the produced T4s by compactQuadruplets
      lstWarning("[MEM-loose] Quadruplets: {} allocated ({:.1f} MB)", nTotalQuadruplets, mb);
    }
    auto quadrupletsOccupancy = quadrupletsDC_->view().quadrupletsOccupancy();
    auto nQuadruplets_view = cms::alpakatools::make_device_view(
        queue_, quadrupletsOccupancy.nQuadruplets(), quadrupletsOccupancy.metadata().size());
    alpaka::memset(queue_, nQuadruplets_view, 0u);
    auto totOccupancyQuadruplets_view = cms::alpakatools::make_device_view(
        queue_, quadrupletsOccupancy.totOccupancyQuadruplets(), quadrupletsOccupancy.metadata().size());
    alpaka::memset(queue_, totOccupancyQuadruplets_view, 0u);
    auto quadruplets = quadrupletsDC_->view().quadruplets();
    auto isDup_view = cms::alpakatools::make_device_view(queue_, quadruplets.isDup(), quadruplets.metadata().size());
    alpaka::memset(queue_, isDup_view, 0u);
  }

  alpaka::exec<Acc2D>(queue_,
                      t4InnerTriplets_workDiv,
                      CreateQuadruplets{},
                      modules_.const_view().modules(),
                      miniDoubletsDC_->const_view().miniDoublets(),
                      segmentsDC_->const_view().segments(),
                      tripletsDC_->const_view().triplets(),
                      tripletsDC_->const_view().tripletsOccupancy(),
                      tripletsDC_->const_view().tripletsBySegment(),
                      tripletsListRangesDC_->const_view().tripletsRangesBySegment(),
                      miniDoubletsDC_->const_view().miniDoubletsOccupancy(),
                      tripletsListRangesDC_->const_view().tripletCountsByMD(),
                      quadrupletsDC_->view().quadruplets(),
                      quadrupletsDC_->view().quadrupletsOccupancy(),
                      rangesDC_->const_view(),
                      ptCut_,
                      t3ConnectedLSMax_buf.data(),
                      t4PassMask_buf.data(),
                      nTripletSlots);

  // Several y blocks per module: the T4s of a dense jet module are not left to one block.
  constexpr unsigned int kT4DupBlocksPerModule = 16;
  auto const removeDupQuadrupletsAfterBuild_workDiv = cms::alpakatools::make_workdiv<Acc3D>(
      {std::max<unsigned int>(nEligibleT4Modules, 1u), kT4DupBlocksPerModule, 1u}, {1, 16, 16});

  alpaka::exec<Acc3D>(queue_,
                      removeDupQuadrupletsAfterBuild_workDiv,
                      RemoveDupQuadrupletsAfterBuild{},
                      quadrupletsDC_->view().quadruplets(),
                      quadrupletsDC_->const_view().quadrupletsOccupancy(),
                      rangesDC_->const_view());

  compactQuadruplets(queue_, nEligibleT4Modules);

  if (objectsStatistics_) {
    addQuadrupletsToEventExplicit();
    memoryLiveMB_ -= t4CountingMB;
  }
}

void LSTEvent::addMiniDoubletsToEventExplicit() {
  auto nMDsCPU_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  auto mdsOccupancy = miniDoubletsDC_->const_view().miniDoubletsOccupancy();
  auto nMDs_view =
      cms::alpakatools::make_device_view(queue_, mdsOccupancy.nMDs(), nLowerModules_);  // exclude pixel part
  alpaka::memcpy(queue_, nMDsCPU_buf, nMDs_view, nLowerModules_);

  auto modules = modules_.const_view().modules();

  // FIXME: replace by ES host data
  auto module_subdets_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_subdets_view =
      cms::alpakatools::make_device_view(queue_, modules.subdets(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_subdets_buf, module_subdets_view, nLowerModules_);

  auto module_layers_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_layers_view =
      cms::alpakatools::make_device_view(queue_, modules.layers(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_layers_buf, module_layers_view, nLowerModules_);

  alpaka::wait(queue_);  // wait for inputs before using them

  auto const* nMDsCPU = nMDsCPU_buf.data();
  auto const* module_subdets = module_subdets_buf.data();
  auto const* module_layers = module_layers_buf.data();

  for (unsigned int i = 0; i < nLowerModules_; i++) {
    if (nMDsCPU[i] != 0) {
      if (module_subdets[i] == Barrel) {
        n_minidoublets_by_layer_barrel_[module_layers[i] - 1] += nMDsCPU[i];
      } else {
        n_minidoublets_by_layer_endcap_[module_layers[i] - 1] += nMDsCPU[i];
      }
    }
  }
}

void LSTEvent::addSegmentsToEventExplicit() {
  auto nSegmentsCPU_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  auto nSegments_buf = cms::alpakatools::make_device_view(
      queue_, segmentsDC_->const_view().segmentsOccupancy().nSegments(), nLowerModules_);
  alpaka::memcpy(queue_, nSegmentsCPU_buf, nSegments_buf, nLowerModules_);

  auto modules = modules_.const_view().modules();

  // FIXME: replace by ES host data
  auto module_subdets_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_subdets_view =
      cms::alpakatools::make_device_view(queue_, modules.subdets(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_subdets_buf, module_subdets_view, nLowerModules_);

  auto module_layers_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_layers_view =
      cms::alpakatools::make_device_view(queue_, modules.layers(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_layers_buf, module_layers_view, nLowerModules_);

  alpaka::wait(queue_);  // wait for inputs before using them

  auto const* nSegmentsCPU = nSegmentsCPU_buf.data();
  auto const* module_subdets = module_subdets_buf.data();
  auto const* module_layers = module_layers_buf.data();

  for (unsigned int i = 0; i < nLowerModules_; i++) {
    if (!(nSegmentsCPU[i] == 0)) {
      if (module_subdets[i] == Barrel) {
        n_segments_by_layer_barrel_[module_layers[i] - 1] += nSegmentsCPU[i];
      } else {
        n_segments_by_layer_endcap_[module_layers[i] - 1] += nSegmentsCPU[i];
      }
    }
  }
}

void LSTEvent::addQuintupletsToEventExplicit() {
  auto quintupletsOccupancy = quintupletsDC_->const_view().quintupletsOccupancy();
  auto nQuintuplets_view =
      cms::alpakatools::make_device_view(queue_, quintupletsOccupancy.nQuintuplets(), nLowerModules_);
  auto nQuintupletsCPU_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  alpaka::memcpy(queue_, nQuintupletsCPU_buf, nQuintuplets_view);

  auto modules = modules_.const_view().modules();

  // FIXME: replace by ES host data
  auto module_subdets_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_subdets_view =
      cms::alpakatools::make_device_view(queue_, modules.subdets(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_subdets_buf, module_subdets_view, nLowerModules_);

  auto module_layers_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_layers_view =
      cms::alpakatools::make_device_view(queue_, modules.layers(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_layers_buf, module_layers_view, nLowerModules_);

  auto module_quintupletModuleIndices_buf = cms::alpakatools::make_host_buffer<int[]>(queue_, nLowerModules_);
  auto rangesOccupancy = rangesDC_->view();
  auto quintupletModuleIndices_view_d =
      cms::alpakatools::make_device_view(queue_, rangesOccupancy.quintupletModuleIndices(), nLowerModules_);
  alpaka::memcpy(queue_, module_quintupletModuleIndices_buf, quintupletModuleIndices_view_d);

  alpaka::wait(queue_);  // wait for inputs before using them

  auto const* nQuintupletsCPU = nQuintupletsCPU_buf.data();
  auto const* module_subdets = module_subdets_buf.data();
  auto const* module_layers = module_layers_buf.data();
  auto const* module_quintupletModuleIndices = module_quintupletModuleIndices_buf.data();

  for (uint16_t i = 0; i < nLowerModules_; i++) {
    if (!(nQuintupletsCPU[i] == 0 or module_quintupletModuleIndices[i] == -1)) {
      if (module_subdets[i] == Barrel) {
        n_quintuplets_by_layer_barrel_[module_layers[i] - 1] += nQuintupletsCPU[i];
      } else {
        n_quintuplets_by_layer_endcap_[module_layers[i] - 1] += nQuintupletsCPU[i];
      }
    }
  }
}

void LSTEvent::addTripletsToEventExplicit() {
  auto tripletsOccupancy = tripletsDC_->const_view().tripletsOccupancy();
  auto nTriplets_view = cms::alpakatools::make_device_view(queue_, tripletsOccupancy.nTriplets(), nLowerModules_);
  auto nTripletsCPU_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  alpaka::memcpy(queue_, nTripletsCPU_buf, nTriplets_view);

  auto modules = modules_.const_view().modules();

  // FIXME: replace by ES host data
  auto module_subdets_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_subdets_view =
      cms::alpakatools::make_device_view(queue_, modules.subdets(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_subdets_buf, module_subdets_view, nLowerModules_);

  auto module_layers_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_layers_view =
      cms::alpakatools::make_device_view(queue_, modules.layers(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_layers_buf, module_layers_view, nLowerModules_);

  alpaka::wait(queue_);  // wait for inputs before using them

  auto const* nTripletsCPU = nTripletsCPU_buf.data();
  auto const* module_subdets = module_subdets_buf.data();
  auto const* module_layers = module_layers_buf.data();

  for (uint16_t i = 0; i < nLowerModules_; i++) {
    if (nTripletsCPU[i] != 0) {
      if (module_subdets[i] == Barrel) {
        n_triplets_by_layer_barrel_[module_layers[i] - 1] += nTripletsCPU[i];
      } else {
        n_triplets_by_layer_endcap_[module_layers[i] - 1] += nTripletsCPU[i];
      }
    }
  }
}

void LSTEvent::addQuadrupletsToEventExplicit() {
  auto quadrupletsOccupancy = quadrupletsDC_->const_view().quadrupletsOccupancy();
  auto nQuadruplets_view =
      cms::alpakatools::make_device_view(queue_, quadrupletsOccupancy.nQuadruplets(), nLowerModules_);
  auto nQuadrupletsCPU_buf = cms::alpakatools::make_host_buffer<unsigned int[]>(queue_, nLowerModules_);
  alpaka::memcpy(queue_, nQuadrupletsCPU_buf, nQuadruplets_view);

  auto modules = modules_.const_view().modules();

  // FIXME: replace by ES host data
  auto module_subdets_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_subdets_view =
      cms::alpakatools::make_device_view(queue_, modules.subdets(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_subdets_buf, module_subdets_view, nLowerModules_);

  auto module_layers_buf = cms::alpakatools::make_host_buffer<short[]>(queue_, nLowerModules_);
  auto module_layers_view =
      cms::alpakatools::make_device_view(queue_, modules.layers(), nLowerModules_);  // only lower modules
  alpaka::memcpy(queue_, module_layers_buf, module_layers_view, nLowerModules_);

  alpaka::wait(queue_);  // wait for inputs before using them

  auto const* nQuadrupletsCPU = nQuadrupletsCPU_buf.data();
  auto const* module_subdets = module_subdets_buf.data();
  auto const* module_layers = module_layers_buf.data();

  for (uint16_t i = 0; i < nLowerModules_; i++) {
    if (nQuadrupletsCPU[i] != 0) {
      if (module_subdets[i] == Barrel) {
        n_quadruplets_by_layer_barrel_[module_layers[i] - 1] += nQuadrupletsCPU[i];
      } else {
        n_quadruplets_by_layer_endcap_[module_layers[i] - 1] += nQuadrupletsCPU[i];
      }
    }
  }
}

unsigned int LSTEvent::getNumberOfMiniDoublets() {
  unsigned int miniDoublets = 0;
  for (auto& it : n_minidoublets_by_layer_barrel_) {
    miniDoublets += it;
  }
  for (auto& it : n_minidoublets_by_layer_endcap_) {
    miniDoublets += it;
  }

  return miniDoublets;
}

unsigned int LSTEvent::getNumberOfMiniDoubletsByLayerBarrel(unsigned int layer) {
  return n_minidoublets_by_layer_barrel_[layer];
}

unsigned int LSTEvent::getNumberOfMiniDoubletsByLayerEndcap(unsigned int layer) {
  return n_minidoublets_by_layer_endcap_[layer];
}

unsigned int LSTEvent::getNumberOfSegments() {
  unsigned int segments = 0;
  for (auto& it : n_segments_by_layer_barrel_) {
    segments += it;
  }
  for (auto& it : n_segments_by_layer_endcap_) {
    segments += it;
  }

  return segments;
}

unsigned int LSTEvent::getNumberOfSegmentsByLayerBarrel(unsigned int layer) {
  return n_segments_by_layer_barrel_[layer];
}

unsigned int LSTEvent::getNumberOfSegmentsByLayerEndcap(unsigned int layer) {
  return n_segments_by_layer_endcap_[layer];
}

unsigned int LSTEvent::getNumberOfTriplets() {
  unsigned int triplets = 0;
  for (auto& it : n_triplets_by_layer_barrel_) {
    triplets += it;
  }
  for (auto& it : n_triplets_by_layer_endcap_) {
    triplets += it;
  }

  return triplets;
}

unsigned int LSTEvent::getNumberOfTripletsByLayerBarrel(unsigned int layer) {
  return n_triplets_by_layer_barrel_[layer];
}

unsigned int LSTEvent::getNumberOfTripletsByLayerEndcap(unsigned int layer) {
  return n_triplets_by_layer_endcap_[layer];
}

int LSTEvent::getNumberOfPixelTriplets() {
  auto nPixelTriplets_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(
      queue_, nPixelTriplets_buf_h, cms::alpakatools::make_device_view(queue_, (*pixelTripletsDC_)->nPixelTriplets()));
  alpaka::wait(queue_);

  return *nPixelTriplets_buf_h.data();
}

int LSTEvent::getNumberOfPixelQuintuplets() {
  auto nPixelQuintuplets_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nPixelQuintuplets_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*pixelQuintupletsDC_)->nPixelQuintuplets()));
  alpaka::wait(queue_);

  return *nPixelQuintuplets_buf_h.data();
}

unsigned int LSTEvent::getNumberOfQuintuplets() {
  unsigned int quintuplets = 0;
  for (auto& it : n_quintuplets_by_layer_barrel_) {
    quintuplets += it;
  }
  for (auto& it : n_quintuplets_by_layer_endcap_) {
    quintuplets += it;
  }

  return quintuplets;
}

unsigned int LSTEvent::getNumberOfQuintupletsByLayerBarrel(unsigned int layer) {
  return n_quintuplets_by_layer_barrel_[layer];
}

unsigned int LSTEvent::getNumberOfQuintupletsByLayerEndcap(unsigned int layer) {
  return n_quintuplets_by_layer_endcap_[layer];
}

int LSTEvent::getNumberOfTrackCandidates() {
  auto nTrackCandidates_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidates_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesBaseDC_)->nTrackCandidates()));
  alpaka::wait(queue_);

  return *nTrackCandidates_buf_h.data();
}

int LSTEvent::getNumberOfPT5TrackCandidates() {
  auto nTrackCandidatesPT5_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidatesPT5_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatespT5()));
  alpaka::wait(queue_);

  return *nTrackCandidatesPT5_buf_h.data();
}

int LSTEvent::getNumberOfPT3TrackCandidates() {
  auto nTrackCandidatesPT3_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidatesPT3_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatespT3()));
  alpaka::wait(queue_);

  return *nTrackCandidatesPT3_buf_h.data();
}

int LSTEvent::getNumberOfPLSTrackCandidates() {
  auto nTrackCandidatesPLS_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidatesPLS_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatespLS()));
  alpaka::wait(queue_);

  return *nTrackCandidatesPLS_buf_h.data();
}

int LSTEvent::getNumberOfPixelTrackCandidates() {
  auto nTrackCandidates_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTrackCandidatesT5_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);
  auto nTrackCandidatesT4_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidates_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesBaseDC_)->nTrackCandidates()));
  alpaka::memcpy(queue_,
                 nTrackCandidatesT5_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatesT5()));
  alpaka::memcpy(queue_,
                 nTrackCandidatesT4_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatesT4()));
  alpaka::wait(queue_);

  return (*nTrackCandidates_buf_h.data()) - (*nTrackCandidatesT5_buf_h.data()) - (*nTrackCandidatesT4_buf_h.data());
}

int LSTEvent::getNumberOfT5TrackCandidates() {
  auto nTrackCandidatesT5_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidatesT5_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatesT5()));
  alpaka::wait(queue_);

  return *nTrackCandidatesT5_buf_h.data();
}

int LSTEvent::getNumberOfT4TrackCandidates() {
  auto nTrackCandidatesT4_buf_h = cms::alpakatools::make_host_buffer<unsigned int>(queue_);

  alpaka::memcpy(queue_,
                 nTrackCandidatesT4_buf_h,
                 cms::alpakatools::make_device_view(queue_, (*trackCandidatesExtendedDC_)->nTrackCandidatesT4()));
  alpaka::wait(queue_);

  return *nTrackCandidatesT4_buf_h.data();
}

unsigned int LSTEvent::getNumberOfQuadruplets() {
  unsigned int quadruplets = 0;
  for (auto& it : n_quadruplets_by_layer_barrel_) {
    quadruplets += it;
  }
  for (auto& it : n_quadruplets_by_layer_endcap_) {
    quadruplets += it;
  }

  return quadruplets;
}

unsigned int LSTEvent::getNumberOfQuadrupletsByLayerBarrel(unsigned int layer) {
  return n_quadruplets_by_layer_barrel_[layer];
}

unsigned int LSTEvent::getNumberOfQuadrupletsByLayerEndcap(unsigned int layer) {
  return n_quadruplets_by_layer_endcap_[layer];
}

template <typename TDev>
LSTInputConstView LSTEvent::getInput(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return lstInputDC_->const_view();
  } else {
    if (!lstInputHC_) {
      lstInputHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, LSTInputSoA>>::copyAsync(queue_, *lstInputDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
    return lstInputHC_->const_view();
  }
}
template LSTInputConstView LSTEvent::getInput<>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getHits(bool sync) {
  if (!hitsDC_ && !hitsHC_)
    lstLogicError("LSTEvent::getHits: hits released after the MD stage; call setKeepHostCopies(true)");
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return HitsViewAccessor<TSoA>::get(hitsDC_ ? hitsDC_->const_view() : hitsHC_->const_view());
  } else {
    if (!hitsHC_) {
      hitsHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, HitsSoA>>::copyAsync(queue_, *hitsDC_));
    }
    // releaseDeviceCollection may have started the copy already
    if (sync)
      alpaka::wait(queue_);  // host consumers expect filled data
    return HitsViewAccessor<TSoA>::get(hitsHC_->const_view());
  }
}
template HitsExtendedConst LSTEvent::getHits<HitsExtendedSoA>(bool);
template HitsRangesConst LSTEvent::getHits<HitsRangesSoA>(bool);

template <typename TDev>
ObjectRangesConst LSTEvent::getRanges(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return rangesDC_->const_view();
  } else {
    if (!rangesHC_) {
      rangesHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, ObjectRangesSoA>>::copyAsync(queue_, *rangesDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
    return rangesHC_->const_view();
  }
}
template ObjectRangesConst LSTEvent::getRanges<>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getMiniDoublets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return MiniDoubletsViewAccessor<TSoA>::get(miniDoubletsDC_->const_view());
  } else {
    if (!miniDoubletsHC_) {
      miniDoubletsHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, MiniDoubletsSoABlocks>>::copyAsync(
              queue_, *miniDoubletsDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
    return MiniDoubletsViewAccessor<TSoA>::get(miniDoubletsHC_->const_view());
  }
}
template MiniDoubletsConst LSTEvent::getMiniDoublets<MiniDoubletsSoA>(bool);
template MiniDoubletsOccupancyConst LSTEvent::getMiniDoublets<MiniDoubletsOccupancySoA>(bool);

template <typename TDev>
MiniDoubletsBuildConst LSTEvent::getMiniDoubletsBuild(bool sync) {
  if (!miniDoubletsBuildDC_ && !miniDoubletsBuildHC_)
    lstLogicError("LSTEvent::getMiniDoubletsBuild: released after the LS stage; call setKeepHostCopies(true)");
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return miniDoubletsBuildDC_ ? miniDoubletsBuildDC_->const_view() : miniDoubletsBuildHC_->const_view();
  } else {
    if (!miniDoubletsBuildHC_) {
      miniDoubletsBuildHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, MiniDoubletsBuildSoA>>::copyAsync(
              queue_, *miniDoubletsBuildDC_));
    }
    // releaseDeviceCollection may have started the copy already
    if (sync)
      alpaka::wait(queue_);  // host consumers expect filled data
    return miniDoubletsBuildHC_->const_view();
  }
}
template MiniDoubletsBuildConst LSTEvent::getMiniDoubletsBuild<>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getSegments(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return SegmentsViewAccessor<TSoA>::get(segmentsDC_->const_view());
  } else {
    if (!segmentsHC_) {
      segmentsHC_.emplace(cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, SegmentsSoABlocks>>::copyAsync(
          queue_, *segmentsDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
    return SegmentsViewAccessor<TSoA>::get(segmentsHC_->const_view());
  }
}
template SegmentsConst LSTEvent::getSegments<SegmentsSoA>(bool);
template SegmentsOccupancyConst LSTEvent::getSegments<SegmentsOccupancySoA>(bool);

template <typename TDev>
PixelSegmentsConst LSTEvent::getPixelSegments(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return pixelSegmentsDC_->const_view();
  } else {
    if (!pixelSegmentsHC_) {
      pixelSegmentsHC_.emplace(cms::alpakatools::CopyToHost<::PortableCollection<TDev, PixelSegmentsSoA>>::copyAsync(
          queue_, *pixelSegmentsDC_));

      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return pixelSegmentsHC_->const_view();
}
template PixelSegmentsConst LSTEvent::getPixelSegments<>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getTriplets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return TripletsViewAccessor<TSoA>::get(tripletsDC_->const_view());
  } else {
    if (!tripletsHC_) {
      tripletsHC_.emplace(cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, TripletsSoABlocks>>::copyAsync(
          queue_, *tripletsDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return TripletsViewAccessor<TSoA>::get(tripletsHC_->const_view());
}
template TripletsConst LSTEvent::getTriplets<TripletsSoA>(bool);
template TripletsOccupancyConst LSTEvent::getTriplets<TripletsOccupancySoA>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getQuadruplets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return QuadrupletsViewAccessor<TSoA>::get(quadrupletsDC_->const_view());
  } else {
    if (!quadrupletsHC_) {
      quadrupletsHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, QuadrupletsSoABlocks>>::copyAsync(
              queue_, *quadrupletsDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return QuadrupletsViewAccessor<TSoA>::get(quadrupletsHC_->const_view());
}
template QuadrupletsConst LSTEvent::getQuadruplets<QuadrupletsSoA>(bool);
template QuadrupletsOccupancyConst LSTEvent::getQuadruplets<QuadrupletsOccupancySoA>(bool);

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getQuintuplets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return QuintupletsViewAccessor<TSoA>::get(quintupletsDC_->const_view());
  } else {
    if (!quintupletsHC_) {
      quintupletsHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, QuintupletsSoABlocks>>::copyAsync(
              queue_, *quintupletsDC_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return QuintupletsViewAccessor<TSoA>::get(quintupletsHC_->const_view());
}
template QuintupletsConst LSTEvent::getQuintuplets<QuintupletsSoA>(bool);
template QuintupletsOccupancyConst LSTEvent::getQuintuplets<QuintupletsOccupancySoA>(bool);

template <typename TDev>
PixelTripletsConst LSTEvent::getPixelTriplets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return pixelTripletsDC_->const_view();
  } else {
    if (!pixelTripletsHC_) {
      pixelTripletsHC_.emplace(cms::alpakatools::CopyToHost<::PortableCollection<TDev, PixelTripletsSoA>>::copyAsync(
          queue_, *pixelTripletsDC_));

      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return pixelTripletsHC_->const_view();
}
template PixelTripletsConst LSTEvent::getPixelTriplets<>(bool);

template <typename TDev>
PixelQuintupletsConst LSTEvent::getPixelQuintuplets(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return pixelQuintupletsDC_->const_view();
  } else {
    if (!pixelQuintupletsHC_) {
      pixelQuintupletsHC_.emplace(
          cms::alpakatools::CopyToHost<::PortableCollection<TDev, PixelQuintupletsSoA>>::copyAsync(
              queue_, *pixelQuintupletsDC_));

      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return pixelQuintupletsHC_->const_view();
}
template PixelQuintupletsConst LSTEvent::getPixelQuintuplets<>(bool);

template <typename TDev>
TrackCandidatesBaseConst LSTEvent::getTrackCandidatesBase(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return trackCandidatesBaseDC_->const_view();
  } else {
    if (!trackCandidatesBaseHC_) {
      trackCandidatesBaseHC_.emplace(
          cms::alpakatools::CopyToHost<::PortableCollection<TDev, TrackCandidatesBaseSoA>>::copyAsync(
              queue_, *trackCandidatesBaseDC_));

      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return trackCandidatesBaseHC_->const_view();
}
template TrackCandidatesBaseConst LSTEvent::getTrackCandidatesBase<>(bool);

template <typename TDev>
TrackCandidatesExtendedConst LSTEvent::getTrackCandidatesExtended(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return trackCandidatesExtendedDC_->const_view();
  } else {
    if (!trackCandidatesExtendedHC_) {
      trackCandidatesExtendedHC_.emplace(
          cms::alpakatools::CopyToHost<::PortableCollection<TDev, TrackCandidatesExtendedSoA>>::copyAsync(
              queue_, *trackCandidatesExtendedDC_));

      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
  }
  return trackCandidatesExtendedHC_->const_view();
}
template TrackCandidatesExtendedConst LSTEvent::getTrackCandidatesExtended<>(bool);

std::unique_ptr<TrackCandidatesBaseDeviceCollection> LSTEvent::releaseTrackCandidatesBaseDeviceCollection() {
  return std::make_unique<TrackCandidatesBaseDeviceCollection>(std::move(trackCandidatesBaseDC_.value()));
}

template <typename TSoA, typename TDev>
typename TSoA::ConstView LSTEvent::getModules(bool sync) {
  if constexpr (std::is_same_v<TDev, DevHost>) {
    return ModulesViewAccessor<TSoA>::get(modules_.const_view());
  } else {
    if (!modulesHC_) {
      modulesHC_.emplace(
          cms::alpakatools::CopyToHost<PortableDeviceCollection<TDev, ModulesSoABlocks>>::copyAsync(queue_, modules_));
      if (sync)
        alpaka::wait(queue_);  // host consumers expect filled data
    }
    return ModulesViewAccessor<TSoA>::get(modulesHC_->const_view());
  }
}
template ModulesConst LSTEvent::getModules<ModulesSoA>(bool);
template ModulesPixelConst LSTEvent::getModules<ModulesPixelSoA>(bool);
