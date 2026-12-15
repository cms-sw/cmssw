// Unit tests of Phase2TrackerClusterMergerAlgorithm: merging of clusters split by the front
// end cluster size cap or chip boundaries (touching clusters), and of clusters separated by
// a block of bad strips.

#include "CondFormats/SiStripObjects/interface/SiStripBadStrip.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "RecoLocalTracker/SiPhase2Clusterizer/plugins/Phase2TrackerClusterMergerAlgorithm.h"

#include <catch2/catch_all.hpp>

#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

namespace {
  constexpr uint32_t kDetId = 0x1A000001;  // any id: the algorithm only uses it to look up bad strips
  constexpr uint32_t kOtherDetId = 0x1A000002;

  // (first row, column, size, over threshold bit)
  struct Cl {
    unsigned int row, col, size, thr = 0;
    bool operator==(const Cl& other) const {
      return std::tie(row, col, size, thr) == std::tie(other.row, other.col, other.size, other.thr);
    }
  };
  std::ostream& operator<<(std::ostream& os, const Cl& c) {
    return os << "{row " << c.row << ", col " << c.col << ", size " << c.size << ", thr " << c.thr << "}";
  }

  // bad strip block: (first row, column, number of strips)
  struct Bad {
    unsigned int row, col, n;
  };

  SiStripBadStrip makePayload(const std::vector<Bad>& blocks, uint32_t detId = kDetId) {
    SiStripBadStrip payload;
    std::vector<unsigned int> encoded;
    for (const auto& b : blocks)
      encoded.push_back(payload.encodePhase2(Phase2TrackerDigi::pixelToChannel(b.row, b.col), b.n));
    payload.put(detId, encoded);
    return payload;
  }

  std::vector<Cl> merge(const std::vector<Cl>& clusters,
                        const SiStripBadStrip* payload,
                        bool handleBadStrips = true,
                        int maxBadStrips = 1) {
    Phase2TrackerCluster1DCollectionNew input, output;
    {
      Phase2TrackerCluster1DCollectionNew::FastFiller filler(input, kDetId);
      for (const auto& c : clusters)
        filler.push_back(Phase2TrackerCluster1D(c.row, c.col, c.size, c.thr));
    }
    {
      Phase2TrackerCluster1DCollectionNew::FastFiller filler(output, kDetId);
      Phase2TrackerClusterMergerAlgorithm().mergeDetUnit(
          *input.begin(), filler, handleBadStrips, payload, maxBadStrips);
    }
    std::vector<Cl> result;
    for (const auto& c : *output.begin())
      result.push_back({c.firstRow(), c.column(), c.size(), c.threshold()});
    return result;
  }
}  // namespace

TEST_CASE("Touching clusters are merged", "[Phase2TrackerClusterMerger]") {
  const auto noBad = makePayload({});

  SECTION("cluster split by the size cap") {
    REQUIRE(merge({{10, 0, 8}, {18, 0, 3}}, &noBad) == std::vector<Cl>{{10, 0, 11}});
  }
  SECTION("cluster split twice") {
    REQUIRE(merge({{10, 0, 8}, {18, 0, 8}, {26, 0, 2}}, &noBad) == std::vector<Cl>{{10, 0, 18}});
  }
  SECTION("separate clusters stay separate") {
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &noBad) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
  SECTION("same rows in different columns are not merged") {
    REQUIRE(merge({{10, 0, 3}, {13, 1, 2}}, &noBad) == std::vector<Cl>{{10, 0, 3}, {13, 1, 2}});
  }
  SECTION("last row of a column and first row of the next are not merged") {
    REQUIRE(merge({{1010, 0, 6}, {0, 1, 2}}, &noBad) == std::vector<Cl>{{1010, 0, 6}, {0, 1, 2}});
  }
  SECTION("the over threshold bit of any piece is kept") {
    REQUIRE(merge({{10, 0, 8, 0}, {18, 0, 2, 1}}, &noBad) == std::vector<Cl>{{10, 0, 10, 1}});
    REQUIRE(merge({{10, 0, 8, 1}, {18, 0, 2, 0}}, &noBad) == std::vector<Cl>{{10, 0, 10, 1}});
  }
  SECTION("unordered input gives the same result") {
    REQUIRE(merge({{26, 0, 2}, {5, 1, 2}, {10, 0, 8}, {18, 0, 8}}, &noBad) == std::vector<Cl>{{10, 0, 18}, {5, 1, 2}});
  }
}

TEST_CASE("Clusters separated by bad strips", "[Phase2TrackerClusterMerger]") {
  SECTION("one bad strip in the gap is bridged and counted in the size") {
    const auto bad = makePayload({{13, 0, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad) == std::vector<Cl>{{10, 0, 6}});
  }
  SECTION("the over threshold bit is kept across a bad strip") {
    const auto bad = makePayload({{13, 0, 1}});
    REQUIRE(merge({{10, 0, 3, 0}, {14, 0, 2, 1}}, &bad) == std::vector<Cl>{{10, 0, 6, 1}});
  }
  SECTION("a gap that is not bad is not bridged") {
    const auto bad = makePayload({{20, 0, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
  SECTION("the same row bad in another column does not count") {
    const auto bad = makePayload({{13, 1, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
  SECTION("bad strips of another module do not count") {
    const auto bad = makePayload({{13, 0, 1}}, kOtherDetId);
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
  SECTION("a block longer than maxBadStrips is not bridged") {
    const auto bad = makePayload({{13, 0, 2}});
    REQUIRE(merge({{10, 0, 3}, {15, 0, 2}}, &bad, true, 1) == std::vector<Cl>{{10, 0, 3}, {15, 0, 2}});
    REQUIRE(merge({{10, 0, 3}, {15, 0, 2}}, &bad, true, 2) == std::vector<Cl>{{10, 0, 7}});
  }
  SECTION("a partly bad gap is not bridged") {
    const auto bad = makePayload({{13, 0, 1}});
    REQUIRE(merge({{10, 0, 3}, {15, 0, 2}}, &bad, true, 2) == std::vector<Cl>{{10, 0, 3}, {15, 0, 2}});
  }
  SECTION("a bad block reaching into the next cluster is not bridged") {
    const auto bad = makePayload({{13, 0, 2}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad, true, 2) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
  SECTION("touching pieces and bad strip gaps in one chain") {
    const auto bad = makePayload({{18, 0, 1}});
    REQUIRE(merge({{10, 0, 8}, {19, 0, 3}}, &bad) == std::vector<Cl>{{10, 0, 12}});
  }
  SECTION("several gaps in one module, bridged or not") {
    // bad strips at row 13 and 25 of column 0, row 6 of column 1, plus unrelated ones
    const auto bad = makePayload({{2, 0, 1}, {13, 0, 1}, {25, 0, 1}, {40, 0, 3}, {6, 1, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}, {17, 0, 3}, {21, 0, 4}, {26, 0, 1}, {3, 1, 3}, {7, 1, 2}}, &bad) ==
            std::vector<Cl>{{10, 0, 6}, {17, 0, 3}, {21, 0, 6}, {3, 1, 6}});
  }
  SECTION("an unordered payload gives the same result") {
    const auto bad = makePayload({{6, 1, 1}, {40, 0, 3}, {25, 0, 1}, {13, 0, 1}, {2, 0, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}, {17, 0, 3}, {21, 0, 4}, {26, 0, 1}, {3, 1, 3}, {7, 1, 2}}, &bad) ==
            std::vector<Cl>{{10, 0, 6}, {17, 0, 3}, {21, 0, 6}, {3, 1, 6}});
  }
}

TEST_CASE("Bad strip handling switched off", "[Phase2TrackerClusterMerger]") {
  SECTION("only touching clusters are merged, and no payload is needed") {
    REQUIRE(merge({{10, 0, 8}, {18, 0, 2}, {21, 0, 2}}, nullptr, false) == std::vector<Cl>{{10, 0, 10}, {21, 0, 2}});
  }
  SECTION("a bad strip gap is not bridged") {
    const auto bad = makePayload({{13, 0, 1}});
    REQUIRE(merge({{10, 0, 3}, {14, 0, 2}}, &bad, false) == std::vector<Cl>{{10, 0, 3}, {14, 0, 2}});
  }
}
