#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderCellGrid_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderCellGrid_h

// The per-event hit table has one entry (cell) per module of the MTD navigation (MTDNavigationSoA): BTL module i is
// cell i, ETL module j is cell (number of BTL modules + j), so the module index of the navigation is the cell.

#include <cstdint>

#include <alpaka/core/Common.hpp>

namespace mtdtrackextender {

  struct CellGrid {
    // number of cells for the given numbers of BTL and ETL modules
    ALPAKA_FN_HOST_ACC static int32_t numCells(int32_t numBtlModules, int32_t numEtlModules) {
      return numBtlModules + numEtlModules;
    }
  };

}  // namespace mtdtrackextender

#endif
