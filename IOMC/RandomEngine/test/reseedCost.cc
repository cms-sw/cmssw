// Measures the cost of the event-mode reseed of each engine of the RandomNumberGeneratorService:
// the MD5 digest of (seed, eventSeedOffset, run, lumi, event), the reseed and one draw.
// Run it pinned to one core.

#include "CLHEP/Random/JamesRandom.h"
#include "CLHEP/Random/MixMaxRng.h"
#include "CLHEP/Random/RanecuEngine.h"
#include "FWCore/Utilities/interface/Digest.h"
#include "IOMC/RandomEngine/interface/TRandomAdaptor.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>

namespace {
  constexpr int kCalls = 100000;
  // The seed limits of the RandomNumberGeneratorService.
  constexpr std::uint32_t kMaxSeedHepJames = 900000000;
  constexpr std::uint32_t kMaxSeedRanecu = 2147483647;

  double nanosecondsPerCall(std::function<double(std::uint32_t)> const& call) {
    double sink = 0.;
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) {
      sink += call(static_cast<std::uint32_t>(i));
    }
    auto const stop = std::chrono::steady_clock::now();
    if (sink < 0.) {
      std::printf("impossible\n");
    }
    return std::chrono::duration<double, std::nano>(stop - start).count() / kCalls;
  }

  // The same input layout as the service: seed, eventSeedOffset, run and lumi (4 bytes each), event (8 bytes).
  std::array<std::uint32_t, 4> digestWords(std::uint32_t event) {
    cms::Digest md5;
    auto appendWord = [&md5](std::uint64_t value, unsigned int bytes) {
      std::array<char, 8> buffer{};
      for (unsigned int i = 0; i < bytes; ++i) {
        buffer[i] = static_cast<char>((value >> (8 * i)) & 0xff);
      }
      md5.append(buffer.data(), bytes);
    };
    appendWord(1234567, 4);
    appendWord(0, 4);
    appendWord(1, 4);
    appendWord(1, 4);
    appendWord(event, 8);
    auto const digest = md5.digest();
    std::array<std::uint32_t, 4> words{};
    for (unsigned int i = 0; i < digest.bytes.size(); ++i) {
      words[i / 4] |= static_cast<std::uint32_t>(digest.bytes[i]) << (8 * (i % 4));
    }
    return words;
  }
}  // namespace

int main() {
  CLHEP::HepJamesRandom james(1);
  CLHEP::MixMaxRng mixMax(1);
  CLHEP::RanecuEngine ranecu;
  edm::TRandomAdaptor tRandom(1);

  std::printf("%-40s %12s\n", "operation", "ns per call");
  std::printf("%-40s %12.1f\n", "MD5 digest only", nanosecondsPerCall([](std::uint32_t event) {
                return static_cast<double>(digestWords(event)[0]);
              }));
  std::printf("%-40s %12.1f\n", "digest + MixMaxRng::setSeed + flat", nanosecondsPerCall([&](std::uint32_t event) {
                auto const words = digestWords(event);
                std::uint64_t const seed = (static_cast<std::uint64_t>(words[1]) << 32) | words[0];
                mixMax.setSeed(static_cast<long>(seed != 0 ? seed : 1), 0);
                return mixMax.flat();
              }));
  std::printf("%-40s %12.1f\n", "digest + MixMaxRng::setSeeds(4) + flat", nanosecondsPerCall([&](std::uint32_t event) {
                auto const words = digestWords(event);
                long const seeds[4] = {words[0], words[1], words[2], words[3]};
                mixMax.setSeeds(seeds, 4);
                return mixMax.flat();
              }));
  std::printf("%-40s %12.1f\n", "digest + HepJamesRandom::setSeed + flat", nanosecondsPerCall([&](std::uint32_t event) {
                james.setSeed(digestWords(event)[0] % (kMaxSeedHepJames + 1U), 0);
                return james.flat();
              }));
  std::printf("%-40s %12.1f\n", "digest + RanecuEngine::setSeeds + flat", nanosecondsPerCall([&](std::uint32_t event) {
                auto const words = digestWords(event);
                long const seeds[2] = {words[0] % kMaxSeedRanecu + 1, words[1] % kMaxSeedRanecu + 1};
                ranecu.setSeeds(seeds, 0);
                return ranecu.flat();
              }));
  std::printf("%-40s %12.1f\n", "digest + TRandom3 setSeed + flat", nanosecondsPerCall([&](std::uint32_t event) {
                auto const word = digestWords(event)[0];
                tRandom.setSeed(word != 0 ? word : 1, 0);
                return tRandom.flat();
              }));
  std::printf("%-40s %12.1f\n", "MixMaxRng::flat", nanosecondsPerCall([&](std::uint32_t) { return mixMax.flat(); }));
  return 0;
}
