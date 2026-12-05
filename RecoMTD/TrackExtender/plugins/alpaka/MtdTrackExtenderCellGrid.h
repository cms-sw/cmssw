#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderCellGrid_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderCellGrid_h

// The cell grid used to find the MTD hits near a track (cells of about 2 cm).
// BTL: (phi, z) cells. ETL: (x, y) cells, one grid per disc.

#include <cmath>

#include <alpaka/core/Common.hpp>

#include "MtdTrackExtenderInputSoA.h"

namespace mtdtrackextender {

  struct CellGrid {
    static constexpr int kBtlNumPhi = 360;
    static constexpr int kBtlNumZ = 300;
    static constexpr float kBtlZMin = -300.f, kBtlZMax = 300.f;  // cm
    static constexpr int kEtlNum = 150;
    static constexpr float kEtlMin = -150.f, kEtlMax = 150.f;  // cm, in x and in y
    static constexpr int kNumEtlDiscs = kNumLayers - 1;
    static constexpr int kBtlCells = kBtlNumPhi * kBtlNumZ;
    static constexpr int kEtlCells = kEtlNum * kEtlNum;
    static constexpr int kNumCells = kBtlCells + kNumEtlDiscs * kEtlCells;

    ALPAKA_FN_HOST_ACC static int clampBin(float value, float low, float high, int numBins) {
      int const bin = static_cast<int>((value - low) / (high - low) * numBins);
      return bin < 0 ? 0 : (bin >= numBins ? numBins - 1 : bin);
    }
    ALPAKA_FN_HOST_ACC static int phiBin(float phi) {  // phi in [-pi, pi]
      return clampBin(phi, -static_cast<float>(M_PI), static_cast<float>(M_PI), kBtlNumPhi);
    }
    ALPAKA_FN_HOST_ACC static int zBin(float globalZ) { return clampBin(globalZ, kBtlZMin, kBtlZMax, kBtlNumZ); }
    ALPAKA_FN_HOST_ACC static int xyBin(float coordinate) { return clampBin(coordinate, kEtlMin, kEtlMax, kEtlNum); }
    ALPAKA_FN_HOST_ACC static int btlCell(int iphi, int iz) { return iz * kBtlNumPhi + iphi; }
    ALPAKA_FN_HOST_ACC static int etlCell(int layer, int ix, int iy) {
      return kBtlCells + (layer - 1) * kEtlCells + iy * kEtlNum + ix;
    }
    ALPAKA_FN_HOST_ACC static int cellOf(int layer, float globalX, float globalY, float globalZ) {
      if (layer == 0)
        return btlCell(phiBin(std::atan2(globalY, globalX)), zBin(globalZ));
      return etlCell(layer, xyBin(globalX), xyBin(globalY));
    }
  };

}  // namespace mtdtrackextender

#endif
