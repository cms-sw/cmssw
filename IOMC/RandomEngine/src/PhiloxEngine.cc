#include "IOMC/RandomEngine/interface/PhiloxEngine.h"

#include "CLHEP/Random/engineIDulong.h"
#include "FWCore/Utilities/interface/EDMException.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace {
  constexpr char const* const kBeginTag = "PhiloxEngine-begin";
  constexpr char const* const kEndTag = "PhiloxEngine-end";
  // The indices in the state vector.
  constexpr std::size_t kEngineIdIndex = 0;
  constexpr std::size_t kSeedIndex = 1;
  constexpr std::size_t kNextBlockLowIndex = 5;
  constexpr std::size_t kNextBlockHighIndex = 6;
  constexpr std::size_t kPositionIndex = 7;
}  // namespace

namespace edm {

  PhiloxEngine::PhiloxEngine() : PhiloxEngine(0) {}

  PhiloxEngine::PhiloxEngine(long seed) : seed_{}, generator_(seed_) { setSeed(seed, 0); }

  double PhiloxEngine::flat() {
    std::uint32_t const low = nextWord();
    return edm::philox::openUniformDouble(low, nextWord());
  }

  void PhiloxEngine::flatArray(int const size, double* vect) {
    for (int i = 0; i < size; ++i) {
      vect[i] = flat();
    }
  }

  PhiloxEngine::operator float() { return edm::philox::openUniformFloat(nextWord()); }

  void PhiloxEngine::setSeed(long seed, int) {
    theSeed = seed;
    auto const bits = static_cast<std::uint64_t>(seed);
    selectSeed(edm::philox::Seed{{static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32), 0, 0}});
  }

  void PhiloxEngine::setSeeds(long const* seeds, int seedNum) {
    edm::philox::Seed words{};
    unsigned int const maxWords = seedNum < 1 ? kWordsPerBlock : std::min<unsigned int>(seedNum, kWordsPerBlock);
    for (unsigned int i = 0; i < maxWords; ++i) {
      if (seedNum < 1 and seeds[i] == 0) {
        break;
      }
      words[i] = static_cast<std::uint32_t>(seeds[i]);
    }
    theSeed = seeds[0];
    selectSeed(words);
  }

  void PhiloxEngine::selectSeed(edm::philox::Seed const& seed) {
    seed_ = seed;
    generator_ = edm::philox::Generator(seed_);
    nextBlock_ = 0;
    position_ = kWordsPerBlock;
  }

  // The low 32 bits of the block index are the block, the high 32 bits the element.
  edm::philox::Counter PhiloxEngine::blockBits(std::uint64_t block) const {
    return generator_.bits(static_cast<std::uint32_t>(block >> 32), static_cast<std::uint32_t>(block));
  }

  std::uint32_t PhiloxEngine::nextWord() {
    if (position_ == kWordsPerBlock) {
      buffer_ = blockBits(nextBlock_);
      ++nextBlock_;
      position_ = 0;
    }
    return buffer_[position_++];
  }

  std::vector<unsigned long> PhiloxEngine::put() const {
    return {CLHEP::engineIDulong<PhiloxEngine>(),
            seed_[0],
            seed_[1],
            seed_[2],
            seed_[3],
            static_cast<std::uint32_t>(nextBlock_),
            static_cast<std::uint32_t>(nextBlock_ >> 32),
            position_};
  }

  bool PhiloxEngine::get(std::vector<unsigned long> const& v) {
    if (v.size() != kStateSize or v[kEngineIdIndex] != CLHEP::engineIDulong<PhiloxEngine>()) {
      return false;
    }
    return getState(v);
  }

  bool PhiloxEngine::getState(std::vector<unsigned long> const& v) {
    if (v.size() != kStateSize) {
      return false;
    }
    // Each word after the engine id is a 32-bit word.
    if (std::any_of(v.begin() + kSeedIndex, v.end(), [](unsigned long word) {
          return word > std::numeric_limits<std::uint32_t>::max();
        })) {
      return false;
    }
    std::uint64_t const nextBlock =
        (static_cast<std::uint64_t>(v[kNextBlockHighIndex]) << 32) | static_cast<std::uint32_t>(v[kNextBlockLowIndex]);
    unsigned long const position = v[kPositionIndex];
    // A partly used block needs a previous block. The state does not change for an invalid input.
    if (position > kWordsPerBlock or (position < kWordsPerBlock and nextBlock == 0)) {
      return false;
    }
    selectSeed(edm::philox::Seed{{static_cast<std::uint32_t>(v[kSeedIndex]),
                                  static_cast<std::uint32_t>(v[kSeedIndex + 1]),
                                  static_cast<std::uint32_t>(v[kSeedIndex + 2]),
                                  static_cast<std::uint32_t>(v[kSeedIndex + 3])}});
    nextBlock_ = nextBlock;
    position_ = static_cast<unsigned int>(position);
    if (position_ < kWordsPerBlock) {
      buffer_ = blockBits(nextBlock_ - 1);
    }
    return true;
  }

  std::ostream& PhiloxEngine::put(std::ostream& os) const {
    os << kBeginTag << "\n";
    for (auto value : put()) {
      os << value << "\n";
    }
    os << kEndTag << "\n";
    return os;
  }

  std::istream& PhiloxEngine::get(std::istream& is) {
    std::string tag;
    is >> tag;
    if (tag != kBeginTag) {
      is.clear(std::ios::badbit | is.rdstate());
      return is;
    }
    return getState(is);
  }

  std::istream& PhiloxEngine::getState(std::istream& is) {
    std::vector<unsigned long> v(kStateSize);
    for (auto& value : v) {
      is >> value;
    }
    std::string tag;
    is >> tag;
    if (not is or tag != kEndTag or not get(v)) {
      is.clear(std::ios::badbit | is.rdstate());
    }
    return is;
  }

  void PhiloxEngine::saveStatus(char const filename[]) const {
    std::ofstream file(filename);
    put(file);
  }

  void PhiloxEngine::restoreStatus(char const filename[]) {
    std::ifstream file(filename);
    if (not get(file)) {
      throw Exception(errors::Configuration)
          << "PhiloxEngine::restoreStatus could not read the state from file \"" << filename << "\"\n";
    }
  }

  void PhiloxEngine::showStatus() const {
    std::cout << "PhiloxEngine seed " << std::hex << seed_[0] << " " << seed_[1] << " " << seed_[2] << " " << seed_[3]
              << std::dec << " next block " << nextBlock_ << " position " << position_ << "\n";
  }

}  // namespace edm
