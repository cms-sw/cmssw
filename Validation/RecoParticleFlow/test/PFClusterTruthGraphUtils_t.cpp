#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_all.hpp>

#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "Validation/RecoParticleFlow/interface/PFClusterTruthGraphUtils.h"

namespace {
  void csr(uint32_t n,
           std::vector<std::pair<uint32_t, uint32_t>> pairs,
           std::vector<uint32_t>& offsets,
           std::vector<uint32_t>& flat) {
    std::sort(pairs.begin(), pairs.end());
    offsets.assign(n + 1, 0);
    for (auto const& pr : pairs)
      ++offsets[pr.first + 1];
    for (uint32_t i = 1; i <= n; ++i)
      offsets[i] += offsets[i - 1];
    flat.assign(pairs.size(), 0);
    auto cursor = offsets;
    for (auto const& pr : pairs)
      flat[cursor[pr.first]++] = pr.second;
  }

  // e- (0) decays at v0 to e- (1) and a brem photon (2); the photon converts at v1 to e+ (3) and e- (4); 5 is unrelated
  constexpr uint32_t kElectron = 0, kElectron2 = 1, kPhoton = 2, kPositron = 3, kElectron3 = 4, kOther = 5;

  truth::Graph bremGraph() {
    truth::Graph g;
    g.particles().resize(6);
    g.vertices().resize(2);
    const std::vector<std::pair<uint32_t, uint32_t>> decays{{kElectron, 0}, {kPhoton, 1}};
    const std::vector<std::pair<uint32_t, uint32_t>> productions{
        {kElectron2, 0}, {kPhoton, 0}, {kPositron, 1}, {kElectron3, 1}};
    std::vector<std::pair<uint32_t, uint32_t>> incoming, outgoing;
    for (auto const& [p, v] : decays)
      incoming.emplace_back(v, p);
    for (auto const& [p, v] : productions)
      outgoing.emplace_back(v, p);
    csr(6, decays, g.particleToDecayVertexOffsets(), g.particleToDecayVertices());
    csr(6, productions, g.particleToProductionVertexOffsets(), g.particleToProductionVertices());
    csr(2, outgoing, g.vertexToOutgoingParticleOffsets(), g.vertexToOutgoingParticles());
    csr(2, incoming, g.vertexToIncomingParticleOffsets(), g.vertexToIncomingParticles());
    return g;
  }
}  // namespace

TEST_CASE("A split cluster is brem/conversion when its particle descends from the object", "[PFClusterTruthGraph]") {
  const auto g = bremGraph();
  REQUIRE(g.isConsistent());
  using pfclustertruth::isBremOrConversion;

  CHECK(isBremOrConversion(g, kElectron, kPhoton));
  CHECK(isBremOrConversion(g, kElectron, kElectron2));
  CHECK(isBremOrConversion(g, kElectron, kElectron3));  // two generations down
  CHECK_FALSE(isBremOrConversion(g, kElectron, kElectron));
  CHECK_FALSE(isBremOrConversion(g, kElectron, kOther));
  CHECK_FALSE(isBremOrConversion(g, kPhoton, kElectron));  // an ancestor is not a descendant
}
