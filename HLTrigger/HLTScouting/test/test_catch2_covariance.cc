// Round trip of the track covariance through its Cholesky form: packing
// (plugins/packCovariance.h) and unpacking (hlt::unpackCovariance).

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "DataFormats/HLTScouting/interface/ScoutingCovariance.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "HLTrigger/HLTScouting/plugins/packCovariance.h"

#include <cmath>

namespace {
  // A track whose covariance has the given uncertainties and correlation matrix.
  reco::Track track(const double sigma[5], const double corr[5][5]) {
    reco::TrackBase::CovarianceMatrix cov;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j)
        cov(i, j) = corr[i][j] * sigma[i] * sigma[j];
    return reco::Track(10., 8., reco::Track::Point(0., 0., 0.), reco::Track::Vector(1., 1., 1.), 1, cov);
  }

  // parameters (q/p, lambda, phi, dxy, dsz) of a typical track: phi-dxy and lambda-dsz
  // almost fully correlated, as measured at the HLT
  const double kSigma[5] = {2e-3, 1.5e-3, 1.2e-3, 8e-3, 4e-2};
  const double kCorr[5][5] = {{1., 0., 0., 0., 0.},
                              {0.02, 1., 0., 0., 0.},
                              {0.35, 0.01, 1., 0., 0.},
                              {-0.33, -0.01, -0.983, 1., 0.},
                              {-0.02, -0.992, -0.01, 0.006, 1.}};
}  // namespace

TEST_CASE("hlt covariance in Cholesky form", "[HLTScouting]") {
  const hlt::CovariancePacking packing;  // 12-bit uncertainties and diagonal, 16-bit off-diagonal, floor 1e-3

  SECTION("a positive-definite matrix comes back") {
    const auto t = track(kSigma, kCorr);
    double sigma[5], L[5][5];
    REQUIRE(hlt::correlationCholesky(t, sigma, L));
    const auto packed = hlt::packCovariance(sigma, L, packing);
    const auto c = hlt::unpackCovariance(packed, packing.offBits, packing.floor);
    for (int i = 0, k = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j, ++k) {
        const double scale = kSigma[i] * kSigma[j];
        // uncertainties to the 12-bit mantissa, correlations to a few 1e-5
        CHECK(std::abs(c[k] - t.covariance(i, j)) < (i == j ? 3e-4 : 2e-4) * scale);
      }
  }

  SECTION("the unpacked matrix is positive-definite") {
    const auto t = track(kSigma, kCorr);
    double sigma[5], L[5][5];
    REQUIRE(hlt::correlationCholesky(t, sigma, L));
    const auto c = hlt::unpackCovariance(hlt::packCovariance(sigma, L, packing), packing.offBits, packing.floor);
    // Cholesky decomposition of the result must succeed
    double M[5][5] = {};
    for (int i = 0, k = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j, ++k)
        M[i][j] = c[k];
    for (int i = 0; i < 5; ++i) {
      for (int j = 0; j < i; ++j) {
        double s = M[i][j];
        for (int k = 0; k < j; ++k)
          s -= M[i][k] * M[j][k];
        M[i][j] = s / M[j][j];
      }
      double d = M[i][i];
      for (int k = 0; k < i; ++k)
        d -= M[i][k] * M[i][k];
      REQUIRE(d > 0.);
      M[i][i] = std::sqrt(d);
    }
  }

  SECTION("a matrix that is not positive-definite is stored without correlations") {
    double corr[5][5];
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        corr[i][j] = kCorr[i][j];
    corr[3][2] = -1.2;  // not a correlation
    const auto t = track(kSigma, corr);
    double sigma[5], L[5][5];
    REQUIRE_FALSE(hlt::correlationCholesky(t, sigma, L));
    const auto c = hlt::unpackCovariance(hlt::packCovariance(sigma, L, packing), packing.offBits, packing.floor);
    for (int i = 0, k = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j, ++k) {
        if (i == j)
          CHECK(std::abs(c[k] - kSigma[i] * kSigma[i]) < 3e-4 * kSigma[i] * kSigma[i]);
        else
          CHECK(c[k] == 0.);
      }
  }
}
