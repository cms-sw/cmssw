#ifndef IOMC_RandomEngine_Philox_h
#define IOMC_RandomEngine_Philox_h

// Counter-based random numbers from the stateless Philox4x32-10 of alpaka
// (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011).
// The functions have no state. Host code and Alpaka kernels call them and get the same bits.

#include <array>
#include <cstdint>

#include <alpaka/core/Common.hpp>
#include <alpaka/rand/RandPhiloxStateless.hpp>

namespace edm::philox {

  using Counter = std::array<std::uint32_t, 4>;
  using Key = std::array<std::uint32_t, 2>;
  // The two words of the key and the two high words of the counter.
  using Seed = std::array<std::uint32_t, 4>;

  namespace detail {
    using Engine = alpaka::rand::PhiloxStateless4x32x10Vector;
    // An alpaka with other multipliers does not give the Random123 values.
    static_assert(Engine::MULTIPLITER_4x32_0() == 0xD2511F53 and Engine::MULTIPLITER_4x32_1() == 0xCD9E8D57,
                  "This alpaka version does not give the Random123 Philox4x32-10 values");
  }  // namespace detail

  // Philox4x32-10: a bijection of the counter for each key.
  ALPAKA_FN_HOST_ACC inline Counter philox4x32(Counter const& ctr, Key const& key) {
    using detail::Engine;
    auto const out = Engine::generate(Engine::Counter{ctr[0], ctr[1], ctr[2], ctr[3]}, Engine::Key{key[0], key[1]});
    return Counter{{out[0], out[1], out[2], out[3]}};
  }

  // The random words of one 128-bit seed, addressed by (element, block).
  // Different (element, block) pairs give different counters, so each pair gives a different group of four words.
  // A single word can occur again.
  // The object is trivially copyable. Pass it to a kernel by value.
  class Generator {
  public:
    ALPAKA_FN_HOST_ACC constexpr explicit Generator(Seed const& seed)
        : key_{{seed[0], seed[1]}}, high_{{seed[2], seed[3]}} {}

    // Four random words for block `block` of element `element`, for example (DetId, draw).
    ALPAKA_FN_HOST_ACC Counter bits(std::uint32_t element, std::uint32_t block) const {
      return philox4x32(Counter{{block, element, high_[0], high_[1]}}, key_);
    }

  private:
    Key key_;
    std::array<std::uint32_t, 2> high_;
  };

  // Uniform in [0, 1): the 24 high bits of the word times 2^-24.
  // A float has 24 significant bits, so the conversion is exact.
  ALPAKA_FN_HOST_ACC constexpr float uniformFloat(std::uint32_t word) {
    return static_cast<float>(word >> 8) * 0x1p-24f;
  }

  // Uniform in [0, 1): 53 bits (all of high, the 21 high bits of low) times 2^-53.
  // A double has 53 significant bits, so the conversion is exact.
  ALPAKA_FN_HOST_ACC constexpr double uniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits53 = (static_cast<std::uint64_t>(high) << 21) | (low >> 11);
    return static_cast<double>(bits53) * 0x1p-53;
  }

  // Uniform in (0, 1): the 23 high bits k of the word give (2k + 1) * 2^-24, the centre of one
  // of 2^23 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  ALPAKA_FN_HOST_ACC constexpr float openUniformFloat(std::uint32_t word) {
    return static_cast<float>(2 * (word >> 9) + 1) * 0x1p-24f;
  }

  // Uniform in (0, 1): the 52 high bits k of (high, low) give (2k + 1) * 2^-53, the centre of one
  // of 2^52 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  ALPAKA_FN_HOST_ACC constexpr double openUniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits52 = ((static_cast<std::uint64_t>(high) << 32) | low) >> 12;
    return static_cast<double>(2 * bits52 + 1) * 0x1p-53;
  }

}  // namespace edm::philox

#endif
