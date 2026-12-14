#ifndef IOMC_RandomEngine_Philox_h
#define IOMC_RandomEngine_Philox_h

// Counter-based random numbers: the Philox4x32-10 function of
// Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011.
// The functions are constexpr and have no state, so host code and device
// code (Alpaka kernels; CUDA needs --expt-relaxed-constexpr) give the same bits.

#include <array>
#include <cstdint>

namespace edm::philox {

  using Counter = std::array<std::uint32_t, 4>;
  using Key = std::array<std::uint32_t, 2>;
  // The two words of the key and the two high words of the counter.
  using Seed = std::array<std::uint32_t, 4>;

  // The multipliers and the key increments of Random123 Philox4x32. The key increments are
  // the fractional parts of the golden ratio and of sqrt(3), times 2^32.
  constexpr std::uint32_t kMultiplier0 = 0xD2511F53;
  constexpr std::uint32_t kMultiplier1 = 0xCD9E8D57;
  constexpr std::uint32_t kWeyl0 = 0x9E3779B9;
  constexpr std::uint32_t kWeyl1 = 0xBB67AE85;
  // The "10" of Philox4x32-10.
  constexpr unsigned int kRounds = 10;

  namespace detail {
    constexpr Counter round(Counter const& ctr, Key const& key) {
      std::uint64_t const product0 = static_cast<std::uint64_t>(kMultiplier0) * ctr[0];
      std::uint64_t const product1 = static_cast<std::uint64_t>(kMultiplier1) * ctr[2];
      // The high and the low 32 bits of each 64-bit product.
      auto const hi0 = static_cast<std::uint32_t>(product0 >> 32);
      auto const lo0 = static_cast<std::uint32_t>(product0);
      auto const hi1 = static_cast<std::uint32_t>(product1 >> 32);
      auto const lo1 = static_cast<std::uint32_t>(product1);
      return Counter{{hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0}};
    }
  }  // namespace detail

  // Philox4x32-10: a bijection of the counter for each key.
  constexpr Counter philox4x32(Counter ctr, Key key) {
    ctr = detail::round(ctr, key);
    for (unsigned int i = 1; i < kRounds; ++i) {
      key[0] += kWeyl0;
      key[1] += kWeyl1;
      ctr = detail::round(ctr, key);
    }
    return ctr;
  }

  // The random words of one 128-bit seed, addressed by (element, block).
  // Different (element, block) pairs give different counters, so the words do not repeat.
  // The object is trivially copyable: pass it to a kernel by value.
  class Generator {
  public:
    constexpr explicit Generator(Seed const& seed) : key_{{seed[0], seed[1]}}, high_{{seed[2], seed[3]}} {}

    // Four random words for block `block` of element `element`, for example (DetId, draw).
    constexpr Counter bits(std::uint32_t element, std::uint32_t block) const {
      return philox4x32(Counter{{block, element, high_[0], high_[1]}}, key_);
    }

  private:
    Key key_;
    std::array<std::uint32_t, 2> high_;
  };

  // Uniform in [0, 1): the 24 high bits of the word times 2^-24.
  // A float has 24 significant bits, so the conversion is exact.
  constexpr float uniformFloat(std::uint32_t word) { return static_cast<float>(word >> 8) * 0x1p-24f; }

  // Uniform in [0, 1): 53 bits (all of high, the 21 high bits of low) times 2^-53.
  // A double has 53 significant bits, so the conversion is exact.
  constexpr double uniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits53 = (static_cast<std::uint64_t>(high) << 21) | (low >> 11);
    return static_cast<double>(bits53) * 0x1p-53;
  }

  // Uniform in (0, 1): the 23 high bits k of the word give (2k + 1) * 2^-24, the centre of one
  // of 2^23 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  constexpr float openUniformFloat(std::uint32_t word) { return static_cast<float>(2 * (word >> 9) + 1) * 0x1p-24f; }

  // Uniform in (0, 1): the 52 high bits k of (high, low) give (2k + 1) * 2^-53, the centre of one
  // of 2^52 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  constexpr double openUniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits52 = ((static_cast<std::uint64_t>(high) << 32) | low) >> 12;
    return static_cast<double>(2 * bits52 + 1) * 0x1p-53;
  }

}  // namespace edm::philox

#endif
