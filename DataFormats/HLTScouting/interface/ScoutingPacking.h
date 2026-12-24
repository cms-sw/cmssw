#ifndef DataFormats_HLTScouting_ScoutingPacking_h
#define DataFormats_HLTScouting_ScoutingPacking_h

// Fixed-step integer encodings of the scouting format: a quantity stored as a small integer
// with a constant step (chi2 / ndof), or a count stored in a byte.
// The steps are part of the format: changing one changes the meaning of the stored data.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hlt::packing {

  // chi2 / ndof: uint8, step 0.05, saturated at 12.75 (code 255). Negative or not finite: 0.
  inline constexpr float kNormChi2Step = 0.05f;
  inline constexpr uint8_t kNormChi2Max = 255;
  inline uint8_t packNormChi2(float x) {
    if (not(x > 0.f))
      return 0;
    if (not std::isfinite(x))
      return kNormChi2Max;
    return static_cast<uint8_t>(std::min(std::lround(x / kNormChi2Step), static_cast<long>(kNormChi2Max)));
  }
  inline float unpackNormChi2(uint8_t i) { return i * kNormChi2Step; }

  // a small non-negative integer (ndof, hit counts) as uint8, saturated at 255
  inline uint8_t packCount(float x) {
    if (not(x > 0.f))
      return 0;
    return static_cast<uint8_t>(std::min(std::lround(x), 255L));
  }

}  // namespace hlt::packing

#endif
