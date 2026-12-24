// Fixed-step integer encodings of the scouting format (ScoutingPacking.h) and their use in
// the packed track.

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "DataFormats/HLTScouting/interface/ScoutingPackedTrack.h"
#include "DataFormats/HLTScouting/interface/ScoutingPacking.h"

#include <cmath>
#include <limits>

using namespace hlt::packing;

namespace {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
}  // namespace

TEST_CASE("chi2 / ndof: step 0.05, saturated at 12.75", "[packing]") {
  REQUIRE(packNormChi2(0.f) == 0);
  REQUIRE(packNormChi2(-1.f) == 0);
  REQUIRE(packNormChi2(kNaN) == 0);
  REQUIRE(unpackNormChi2(packNormChi2(1.23f)) == Catch::Approx(1.25f));
  REQUIRE(packNormChi2(12.75f) == 255);
  REQUIRE(packNormChi2(100.f) == 255);
  REQUIRE(packNormChi2(kInf) == 255);
  for (float x = 0.f; x < 12.7f; x += 0.013f)
    REQUIRE(std::abs(unpackNormChi2(packNormChi2(x)) - x) <= 0.5f * kNormChi2Step * (1.f + 1e-3f));
}

TEST_CASE("counts: rounded, saturated at 255", "[packing]") {
  REQUIRE(packCount(17.f) == 17);
  REQUIRE(packCount(-3.f) == 0);
  REQUIRE(packCount(300.f) == 255);
}

TEST_CASE("accessors of the packed track", "[packing]") {
  hlt::ScoutingPackedTrack t;
  t.normChi2Packed = packNormChi2(1.5f);
  t.ndof = 20;
  REQUIRE(t.normalizedChi2() == Catch::Approx(1.5f));
  REQUIRE(t.chi2() == Catch::Approx(30.f));
}
