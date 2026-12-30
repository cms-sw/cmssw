#include <bit>
#include <cstdint>
#include <cstdio>

#include <alpaka/alpaka.hpp>

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "IOMC/RandomEngine/interface/Philox.h"

// each test binary is built for a single Alpaka backend
using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {
  // 2^18 elements x 4 blocks x 4 words = 4.2 million words.
  constexpr std::uint32_t kElements = 1 << 18;
  constexpr std::uint32_t kBlocks = 4;
  constexpr std::uint32_t kWordsPerBlock = 4;
  constexpr std::uint32_t kWords = kElements * kBlocks * kWordsPerBlock;
  // The output does not depend on the number of threads in an alpaka block.
  constexpr std::uint32_t kThreadsPerBlock = 256;

  struct PhiloxKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  edm::philox::Generator generator,
                                  std::uint32_t* __restrict__ words,
                                  float* __restrict__ floats,
                                  double* __restrict__ doubles,
                                  float* __restrict__ openFloats,
                                  double* __restrict__ openDoubles) const {
      for (auto element : cms::alpakatools::uniform_elements(acc, kElements)) {
        for (std::uint32_t block = 0; block < kBlocks; ++block) {
          auto const bits = generator.bits(element, block);
          auto const first = (element * kBlocks + block) * kWordsPerBlock;
          for (std::uint32_t word = 0; word < kWordsPerBlock; ++word) {
            words[first + word] = bits[word];
            floats[first + word] = edm::philox::uniformFloat(bits[word]);
            openFloats[first + word] = edm::philox::openUniformFloat(bits[word]);
          }
          doubles[first / 2] = edm::philox::uniformDouble(bits[0], bits[1]);
          doubles[first / 2 + 1] = edm::philox::uniformDouble(bits[2], bits[3]);
          openDoubles[first / 2] = edm::philox::openUniformDouble(bits[0], bits[1]);
          openDoubles[first / 2 + 1] = edm::philox::openUniformDouble(bits[2], bits[3]);
        }
      }
    }
  };
}  // namespace

TEST_CASE("Philox random numbers on the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend",
          "[" EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) "]") {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    FAIL("No devices available for the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend, "
         "the test will be skipped.");
  }

  SECTION("device output equals host output") {
    // Any seed.
    edm::philox::Generator const generator(edm::philox::Seed{{1234567, 42, 7, 12345}});

    auto words_h = cms::alpakatools::make_host_buffer<std::uint32_t[], Platform>(kWords);
    auto floats_h = cms::alpakatools::make_host_buffer<float[], Platform>(kWords);
    auto doubles_h = cms::alpakatools::make_host_buffer<double[], Platform>(kWords / 2);
    auto openFloats_h = cms::alpakatools::make_host_buffer<float[], Platform>(kWords);
    auto openDoubles_h = cms::alpakatools::make_host_buffer<double[], Platform>(kWords / 2);

    for (auto const& device : cms::alpakatools::devices<Platform>()) {
      std::printf("Test Philox on %s\n", alpaka::getName(device).c_str());
      auto queue = Queue(device);
      auto words_d = cms::alpakatools::make_device_buffer<std::uint32_t[]>(queue, kWords);
      auto floats_d = cms::alpakatools::make_device_buffer<float[]>(queue, kWords);
      auto doubles_d = cms::alpakatools::make_device_buffer<double[]>(queue, kWords / 2);
      auto openFloats_d = cms::alpakatools::make_device_buffer<float[]>(queue, kWords);
      auto openDoubles_d = cms::alpakatools::make_device_buffer<double[]>(queue, kWords / 2);

      auto const workDiv = cms::alpakatools::make_workdiv<Acc1D>(
          cms::alpakatools::divide_up_by(kElements, kThreadsPerBlock), kThreadsPerBlock);
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          PhiloxKernel{},
                          generator,
                          words_d.data(),
                          floats_d.data(),
                          doubles_d.data(),
                          openFloats_d.data(),
                          openDoubles_d.data());
      alpaka::memcpy(queue, words_h, words_d);
      alpaka::memcpy(queue, floats_h, floats_d);
      alpaka::memcpy(queue, doubles_h, doubles_d);
      alpaka::memcpy(queue, openFloats_h, openFloats_d);
      alpaka::memcpy(queue, openDoubles_h, openDoubles_d);
      alpaka::wait(queue);

      std::uint32_t differentWords = 0;
      std::uint32_t differentFloats = 0;
      std::uint32_t differentDoubles = 0;
      for (std::uint32_t element = 0; element < kElements; ++element) {
        for (std::uint32_t block = 0; block < kBlocks; ++block) {
          auto const bits = generator.bits(element, block);
          auto const first = (element * kBlocks + block) * kWordsPerBlock;
          for (std::uint32_t word = 0; word < kWordsPerBlock; ++word) {
            differentWords += words_h[first + word] != bits[word];
            differentFloats += std::bit_cast<std::uint32_t>(floats_h[first + word]) !=
                               std::bit_cast<std::uint32_t>(edm::philox::uniformFloat(bits[word]));
            differentFloats += std::bit_cast<std::uint32_t>(openFloats_h[first + word]) !=
                               std::bit_cast<std::uint32_t>(edm::philox::openUniformFloat(bits[word]));
          }
          differentDoubles += std::bit_cast<std::uint64_t>(doubles_h[first / 2]) !=
                              std::bit_cast<std::uint64_t>(edm::philox::uniformDouble(bits[0], bits[1]));
          differentDoubles += std::bit_cast<std::uint64_t>(doubles_h[first / 2 + 1]) !=
                              std::bit_cast<std::uint64_t>(edm::philox::uniformDouble(bits[2], bits[3]));
          differentDoubles += std::bit_cast<std::uint64_t>(openDoubles_h[first / 2]) !=
                              std::bit_cast<std::uint64_t>(edm::philox::openUniformDouble(bits[0], bits[1]));
          differentDoubles += std::bit_cast<std::uint64_t>(openDoubles_h[first / 2 + 1]) !=
                              std::bit_cast<std::uint64_t>(edm::philox::openUniformDouble(bits[2], bits[3]));
        }
      }
      std::printf("%u words, %u floats, %u doubles differ\n", differentWords, differentFloats, differentDoubles);
      CHECK(differentWords == 0);
      CHECK(differentFloats == 0);
      CHECK(differentDoubles == 0);
    }
  }
}
