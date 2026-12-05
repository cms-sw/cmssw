#ifndef HLTrigger_HLTScouting_plugins_packCovariance_h
#define HLTrigger_HLTScouting_plugins_packCovariance_h

// Packing of a track covariance matrix in Cholesky form (hlt::ScoutingTrackCovCholD). The
// unpacking is in DataFormats/HLTScouting/interface/ScoutingCovariance.h.

#include "DataFormats/Math/interface/libminifloat.h"
#include "DataFormats/HLTScouting/interface/ScoutingTrackCovCholD.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"

#include <algorithm>
#include <cmath>

namespace hlt {

  struct CovariancePacking {
    int sigmaBits = 12;   // mantissa bits of the five uncertainties
    int diagBits = 12;    // mantissa bits of the diagonal of the Cholesky factor; 0: implied by unit rows
    int offBits = 16;     // bits of the fixed-point off-diagonal elements, sign included
    double floor = 1e-3;  // smallest value of the diagonal, stored or implied

    CovariancePacking() = default;
    explicit CovariancePacking(const edm::ParameterSet& ps)
        : sigmaBits(ps.getParameter<int>("sigmaBits")),
          diagBits(ps.getParameter<int>("diagBits")),
          offBits(ps.getParameter<int>("offBits")),
          floor(ps.getParameter<double>("floor")) {
      if (offBits < 2 or offBits > 16)
        throw cms::Exception("Configuration") << "offBits must be between 2 and 16";
      if (sigmaBits < 1 or sigmaBits > 22 or diagBits < 0 or diagBits > 22)
        throw cms::Exception("Configuration") << "sigmaBits must be between 1 and 22, diagBits between 0 and 22";
      if (not(floor > 0. and floor < 1.))
        throw cms::Exception("Configuration") << "floor must be positive and smaller than 1";
    }

    // defaults: the most accurate of the variants studied
    static void fillDescription(edm::ParameterSetDescription& desc) {
      desc.add<int>("sigmaBits", 12)->setComment("mantissa bits of the five uncertainties, 1 to 22");
      desc.add<int>("diagBits", 12)
          ->setComment(
              "mantissa bits of the diagonal of the Cholesky factor, 1 to 22; 0: not stored, implied by unit rows");
      desc.add<int>("offBits", 16)->setComment("bits of the fixed-point off-diagonal elements, sign included, 2 to 16");
      desc.add<double>("floor", 1e-3)
          ->setComment(
              "smallest value of the diagonal of the Cholesky factor, stored or implied; it is needed again, "
              "with offBits, to unpack");
    }
  };

  // Cholesky factor of the correlation matrix of a track, and its uncertainties. Returns
  // false, with L the identity, if the matrix is not positive-definite.
  inline bool correlationCholesky(const reco::Track& t, double sigma[5], double L[5][5]) {
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
      const double v = t.covariance(i, i);
      ok = ok and v > 0. and std::isfinite(v);
      sigma[i] = (v > 0. and std::isfinite(v)) ? std::sqrt(v) : 0.;
    }
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        L[i][j] = 0.;
    for (int i = 0; ok and i < 5; ++i) {
      for (int j = 0; j <= i; ++j) {
        double s = (i == j) ? 1. : t.covariance(i, j) / (sigma[i] * sigma[j]);
        for (int k = 0; k < j; ++k)
          s -= L[i][k] * L[j][k];
        if (i == j) {
          if (not(s > 0.)) {
            ok = false;
            break;
          }
          L[i][i] = std::sqrt(s);
        } else {
          L[i][j] = s / L[j][j];
        }
      }
    }
    if (not ok)
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
          L[i][j] = (i == j) ? 1. : 0.;
    return ok;
  }

  inline hlt::ScoutingTrackCovCholD packCovariance(const double sigma[5],
                                                   const double L[5][5],
                                                   const CovariancePacking& p) {
    const double scale = (1 << (p.offBits - 1)) - 1;
    auto red = [](double x, int bits) {
      return MiniFloatConverter::reduceMantissaToNbitsRounding(static_cast<float>(x), bits);
    };
    // explicit diagonal, not below the floor; 0 if it is left implied
    auto diag = [&](int i) { return p.diagBits ? red(std::max(L[i][i], p.floor), p.diagBits) : 0.f; };
    hlt::ScoutingTrackCovCholD c;
    c.s0 = red(sigma[0], p.sigmaBits);
    c.s1 = red(sigma[1], p.sigmaBits);
    c.s2 = red(sigma[2], p.sigmaBits);
    c.s3 = red(sigma[3], p.sigmaBits);
    c.s4 = red(sigma[4], p.sigmaBits);
    c.d1 = diag(1);
    c.d2 = diag(2);
    c.d3 = diag(3);
    c.d4 = diag(4);
    c.l10 = std::lround(L[1][0] * scale);
    c.l20 = std::lround(L[2][0] * scale);
    c.l21 = std::lround(L[2][1] * scale);
    c.l30 = std::lround(L[3][0] * scale);
    c.l31 = std::lround(L[3][1] * scale);
    c.l32 = std::lround(L[3][2] * scale);
    c.l40 = std::lround(L[4][0] * scale);
    c.l41 = std::lround(L[4][1] * scale);
    c.l42 = std::lround(L[4][2] * scale);
    c.l43 = std::lround(L[4][3] * scale);
    return c;
  }

}  // namespace hlt

#endif
