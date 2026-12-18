#include "catch2/catch_all.hpp"

#include "CLHEP/Random/MixMaxRng.h"
#include "IOMC/RandomEngine/interface/PhiloxEngine.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace {
  std::vector<double> draw(CLHEP::HepRandomEngine& engine, int n) {
    std::vector<double> values(n);
    engine.flatArray(n, values.data());
    return values;
  }
}  // namespace

TEST_CASE("PhiloxEngine returns the blocks of its seed in order", "[PhiloxEngine]") {
  long const seeds[4] = {11, 22, 33, 44};
  edm::PhiloxEngine engine;
  engine.setSeeds(seeds, 4);
  edm::philox::Generator const generator(edm::philox::Seed{{11, 22, 33, 44}});
  auto const block0 = generator.bits(0, 0);
  auto const block1 = generator.bits(0, 1);
  CHECK(static_cast<unsigned int>(engine) == block0[0]);
  CHECK(static_cast<unsigned int>(engine) == block0[1]);
  CHECK(static_cast<unsigned int>(engine) == block0[2]);
  CHECK(static_cast<unsigned int>(engine) == block0[3]);
  CHECK(static_cast<unsigned int>(engine) == block1[0]);
}

TEST_CASE("PhiloxEngine values equal the Philox.h conversions", "[PhiloxEngine]") {
  long const seeds[4] = {11, 22, 33, 44};
  edm::PhiloxEngine engine;
  engine.setSeeds(seeds, 4);
  edm::philox::Generator const generator(edm::philox::Seed{{11, 22, 33, 44}});
  auto const block0 = generator.bits(0, 0);
  auto const block1 = generator.bits(0, 1);
  CHECK(engine.flat() == edm::philox::openUniformDouble(block0[0], block0[1]));
  CHECK(engine.flat() == edm::philox::openUniformDouble(block0[2], block0[3]));
  CHECK(static_cast<float>(engine) == edm::philox::openUniformFloat(block1[0]));
}

TEST_CASE("PhiloxEngine values are in (0, 1)", "[PhiloxEngine]") {
  edm::PhiloxEngine engine(1);
  for (double value : draw(engine, 100000)) {
    REQUIRE(value > 0.);
    REQUIRE(value < 1.);
  }
  for (int i = 0; i < 100000; ++i) {
    float const value = static_cast<float>(engine);
    REQUIRE(value > 0.f);
    REQUIRE(value < 1.f);
  }
}

TEST_CASE("PhiloxEngine reseed restarts the sequence", "[PhiloxEngine]") {
  long const seeds[4] = {1, 2, 3, 4};
  edm::PhiloxEngine engine;
  engine.setSeeds(seeds, 4);
  auto const first = draw(engine, 7);
  engine.setSeeds(seeds, 4);
  CHECK(draw(engine, 7) == first);
  long const otherSeeds[4] = {1, 2, 3, 5};
  engine.setSeeds(otherSeeds, 4);
  CHECK(draw(engine, 7) != first);
}

TEST_CASE("PhiloxEngine state round trip", "[PhiloxEngine]") {
  long const seeds[4] = {5, 6, 7, 8};
  for (int skip : {0, 1, 2, 3, 4, 5}) {
    edm::PhiloxEngine engine;
    engine.setSeeds(seeds, 4);
    for (int i = 0; i < skip; ++i) {
      static_cast<void>(static_cast<unsigned int>(engine));
    }
    auto const state = engine.put();
    std::ostringstream text;
    engine.put(text);
    auto const expected = draw(engine, 9);

    edm::PhiloxEngine fromVector;
    REQUIRE(fromVector.get(state));
    CHECK(draw(fromVector, 9) == expected);

    edm::PhiloxEngine fromText;
    std::istringstream input(text.str());
    REQUIRE(fromText.get(input));
    CHECK(draw(fromText, 9) == expected);
  }
}

TEST_CASE("PhiloxEngine rejects a foreign state", "[PhiloxEngine]") {
  CLHEP::MixMaxRng mixMax(1);
  edm::PhiloxEngine engine;
  CHECK_FALSE(engine.get(mixMax.put()));
}

TEST_CASE("PhiloxEngine setSeed uses the 64 bits of the seed", "[PhiloxEngine]") {
  edm::PhiloxEngine low(5);
  edm::PhiloxEngine high(5 + (1L << 32));
  CHECK(draw(low, 4) != draw(high, 4));
}

TEST_CASE("PhiloxEngine keeps its state for an invalid input", "[PhiloxEngine]") {
  edm::PhiloxEngine engine(3);
  auto state = engine.put();
  auto const expected = draw(engine, 5);
  REQUIRE(engine.get(state));
  auto invalid = state;
  // The state is: engine id, the 4 words of the seed, the low and the high word of the next block, position.
  invalid[1] += 1;
  invalid[7] = 2;  // a partly used block with no previous block
  CHECK_FALSE(engine.get(invalid));
  CHECK(draw(engine, 5) == expected);
}

TEST_CASE("PhiloxEngine rejects a state word above 32 bits", "[PhiloxEngine]") {
  edm::PhiloxEngine engine(3);
  auto const state = engine.put();
  auto const expected = draw(engine, 5);
  REQUIRE(engine.get(state));
  for (std::size_t i = 1; i < state.size(); ++i) {
    auto invalid = state;
    invalid[i] += 1UL << 32;
    CHECK_FALSE(engine.get(invalid));
  }
  CHECK(draw(engine, 5) == expected);
}

TEST_CASE("PhiloxEngine rejects a wrong position or state size", "[PhiloxEngine]") {
  edm::PhiloxEngine engine(3);
  auto const state = engine.put();
  auto invalid = state;
  invalid[7] = 5;
  CHECK_FALSE(engine.get(invalid));
  auto shorter = state;
  shorter.pop_back();
  CHECK_FALSE(engine.get(shorter));
  auto longer = state;
  longer.push_back(0);
  CHECK_FALSE(engine.get(longer));
}

TEST_CASE("PhiloxEngine restores a block index above 2^32", "[PhiloxEngine]") {
  edm::PhiloxEngine engine(1);
  auto state = engine.put();
  // Next block 2^32 + 3, position 2: the buffer holds block 2^32 + 2.
  state[5] = 3;
  state[6] = 1;
  state[7] = 2;
  REQUIRE(engine.get(state));
  auto const block = edm::philox::Generator(edm::philox::Seed{{1, 0, 0, 0}}).bits(1, 2);
  CHECK(static_cast<unsigned int>(engine) == block[2]);
  CHECK(static_cast<unsigned int>(engine) == block[3]);
}

TEST_CASE("PhiloxEngine setSeeds with seedNum < 1 ends at the first 0", "[PhiloxEngine]") {
  long const seeds[4] = {9, 8, 0, 7};
  edm::PhiloxEngine engine;
  engine.setSeeds(seeds, 0);
  auto const block = edm::philox::Generator(edm::philox::Seed{{9, 8, 0, 0}}).bits(0, 0);
  CHECK(static_cast<unsigned int>(engine) == block[0]);
}

TEST_CASE("PhiloxEngine saveStatus and restoreStatus", "[PhiloxEngine]") {
  std::string const file = "testPhiloxEngineStatus.conf";
  edm::PhiloxEngine engine(11);
  static_cast<void>(static_cast<unsigned int>(engine));
  engine.saveStatus(file.c_str());
  auto const expected = draw(engine, 9);
  edm::PhiloxEngine restored;
  restored.restoreStatus(file.c_str());
  CHECK(draw(restored, 9) == expected);
  std::remove(file.c_str());
  CHECK_THROWS(restored.restoreStatus("testPhiloxEngineNoSuchFile.conf"));
}

TEST_CASE("PhiloxEngine moments", "[PhiloxEngine]") {
  // Mean 1/2, variance 1/12 and lag-1 correlation 0, each within 5 standard deviations
  // (the standard deviations are in test_catch2_Philox.cc).
  constexpr int kCount = 1 << 20;
  edm::PhiloxEngine engine(7);
  auto const values = draw(engine, kCount);
  double sum = 0., sum2 = 0., sumLag = 0.;
  for (int i = 0; i < kCount; ++i) {
    sum += values[i];
    sum2 += values[i] * values[i];
    if (i > 0) {
      sumLag += (values[i] - 0.5) * (values[i - 1] - 0.5);
    }
  }
  double const mean = sum / kCount;
  double const variance = sum2 / kCount - mean * mean;
  CHECK(std::abs(mean - 0.5) < 5. * std::sqrt(1. / 12. / kCount));
  CHECK(std::abs(variance - 1. / 12.) < 5. * std::sqrt((1. / 80. - 1. / 144.) / kCount));
  CHECK(std::abs(sumLag / kCount * 12.) < 5. / std::sqrt(kCount));
}
