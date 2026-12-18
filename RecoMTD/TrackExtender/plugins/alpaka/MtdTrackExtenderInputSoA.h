#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputSoA_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputSoA_h

// Internal tables of the MTD track extension (not event products).
//   Tracks:  one row per input track.
//   Hits:    one row per MTD hit, sorted by (layer, cell); each hit carries its module plane.
//   Cells:   start index of the hits of every module in the hit table (CSR), size numCells + 1 (CellGrid).
//   Records: scratch, one row per (track, layer) with the best hit found in that layer.

#include <cstdint>

#include <Eigen/Core>

#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace mtdtrackextender {

  // the curvilinear 5x5 covariance, lower triangle
  constexpr int kNumCovarianceElements = 15;
  using Vector15f = Eigen::Matrix<float, kNumCovarianceElements, 1>;

  // MTD layers: 0 = BTL, 1/2 = ETL -z disc 1/2, 3/4 = ETL +z disc 1/2
  constexpr int kNumLayers = 5;
  constexpr int kFirstPositiveEtlLayer = 3;

  GENERATE_SOA_LAYOUT(MtdTrackInLayout,
                      SOA_COLUMN(bool, valid),  // false if the track has no TrackExtra (no outer state)
                      SOA_COLUMN(float, charge),
                      SOA_COLUMN(float, bz),  // field at the outer state (T)
                      SOA_COLUMN(float, outX),
                      SOA_COLUMN(float, outY),
                      SOA_COLUMN(float, outZ),
                      SOA_COLUMN(float, outPx),
                      SOA_COLUMN(float, outPy),
                      SOA_COLUMN(float, outPz),
                      SOA_EIGEN_COLUMN(Vector15f, outCov),  // curvilinear 5x5, lower triangle
                      SOA_COLUMN(float, x0),                // reference point (PCA)
                      SOA_COLUMN(float, y0),
                      SOA_COLUMN(float, z0),
                      SOA_COLUMN(float, ptPca),
                      SOA_COLUMN(float, pPca),
                      SOA_COLUMN(float, cosThetaPca),
                      SOA_COLUMN(float, sigmaPPca),
                      // tracker part of the path and of the time of flight, PCA -> outermost hit, summed over the
                      // steps between the hit states of the fit (TrackExtra::trajParams)
                      SOA_COLUMN(float, trackerPath),   // cm
                      SOA_COLUMN(float, trackerTofPi),  // ns, pion / kaon / proton hypothesis
                      SOA_COLUMN(float, trackerTofK),
                      SOA_COLUMN(float, trackerTofP))

  GENERATE_SOA_LAYOUT(MtdHitInLayout,
                      SOA_COLUMN(int8_t, layer),
                      SOA_COLUMN(uint32_t, detId),
                      SOA_COLUMN(int32_t, orig),  // index of the hit in the input MTDTrackingDetSetVector data
                      SOA_COLUMN(float, planeX),  // module plane: position and local axes
                      SOA_COLUMN(float, planeY),
                      SOA_COLUMN(float, planeZ),
                      SOA_COLUMN(float, axX),
                      SOA_COLUMN(float, axY),
                      SOA_COLUMN(float, axZ),
                      SOA_COLUMN(float, ayX),
                      SOA_COLUMN(float, ayY),
                      SOA_COLUMN(float, ayZ),
                      SOA_COLUMN(float, nX),
                      SOA_COLUMN(float, nY),
                      SOA_COLUMN(float, nZ),
                      SOA_COLUMN(float, halfX),  // module half-width / half-length (legacy compatibility test)
                      SOA_COLUMN(float, halfY),
                      SOA_COLUMN(float, lx),  // hit local position and error
                      SOA_COLUMN(float, ly),
                      SOA_COLUMN(float, exx),
                      SOA_COLUMN(float, exy),
                      SOA_COLUMN(float, eyy),
                      SOA_COLUMN(float, time),
                      SOA_COLUMN(float, timeError),
                      SOA_COLUMN(float, gx),  // hit global position
                      SOA_COLUMN(float, gy),
                      SOA_COLUMN(float, gz))

  GENERATE_SOA_LAYOUT(MtdCellLayout, SOA_COLUMN(int32_t, start))

  GENERATE_SOA_LAYOUT(MtdRecordLayout,
                      SOA_COLUMN(int32_t, hit),  // best hit passing the cuts, -1 if none
                      SOA_COLUMN(float, estimator),
                      SOA_COLUMN(float, timeChi2),
                      // signed path from the outer state to the hit plane, updated with the hit
                      SOA_COLUMN(float, path),
                      SOA_COLUMN(float, sigmaPath))  // error of that path from the updated crossing on the plane

  using MtdTrackInSoA = MtdTrackInLayout<>;
  using MtdHitInSoA = MtdHitInLayout<>;
  using MtdCellSoA = MtdCellLayout<>;
  using MtdRecordSoA = MtdRecordLayout<>;

}  // namespace mtdtrackextender

#endif
