#ifndef DataFormats_HLTScouting_ScoutingCovariance_h
#define DataFormats_HLTScouting_ScoutingCovariance_h

// Unpacking of the track covariance stored in Cholesky form (ScoutingTrackCovCholD.h).
//
// The result is the lower triangle of the covariance matrix, in double precision, in the
// order of reco::TrackBase: (0,0), (1,0), (1,1), (2,0), ...
//
// What is guaranteed, for any stored content with positive uncertainties and a positive
// floor: the factor has a positive diagonal, so the matrix is positive-definite in exact
// arithmetic. With a floor of 0 and an implied diagonal it can be singular.
// What is NOT guaranteed: that the matrix is still positive-definite once its 15 elements
// are rounded to 32-bit floats, as when it is written into a reco::Track. That depends on
// how close to singular it is, i.e. on the floor and on the precision of the stored members.

#include "DataFormats/HLTScouting/interface/ScoutingTrackCovCholD.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace hlt {

  using CovarianceLowerTriangle = std::array<double, 15>;

  // offBits (2 to 16) and floor (> 0) are those of the producer (HLTScoutingTrackCovarianceProducer):
  // they are not stored with the objects, but are in the provenance of the file. A diagonal element stored as 0
  // is implied by the unit length of the row. No diagonal element is taken smaller than
  // floor; the rows are then normalised.
  inline CovarianceLowerTriangle unpackCovariance(const ScoutingTrackCovCholD& c, int offBits, double floor) {
    const double sigma[5] = {c.s0, c.s1, c.s2, c.s3, c.s4};
    const double d[5] = {1., c.d1, c.d2, c.d3, c.d4};
    const double scale = (1 << (offBits - 1)) - 1;
    double L[5][5] = {{1., 0., 0., 0., 0.},
                      {c.l10 / scale, 0., 0., 0., 0.},
                      {c.l20 / scale, c.l21 / scale, 0., 0., 0.},
                      {c.l30 / scale, c.l31 / scale, c.l32 / scale, 0., 0.},
                      {c.l40 / scale, c.l41 / scale, c.l42 / scale, c.l43 / scale, 0.}};
    for (int i = 1; i < 5; ++i) {
      double s2 = 0.;
      for (int j = 0; j < i; ++j)
        s2 += L[i][j] * L[i][j];
      L[i][i] = std::max(d[i] > 0. ? d[i] : std::sqrt(std::max(1. - s2, 0.)), floor);
      const double norm = std::sqrt(s2 + L[i][i] * L[i][i]);
      for (int j = 0; j <= i; ++j)
        L[i][j] /= norm;
    }
    // C = D L L^T D, with D the diagonal matrix of the uncertainties
    CovarianceLowerTriangle cov;
    int k = 0;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j) {
        double r = 0.;
        for (int m = 0; m <= j; ++m)
          r += L[i][m] * L[j][m];
        cov[k++] = r * sigma[i] * sigma[j];
      }
    return cov;
  }

}  // namespace hlt

#endif
