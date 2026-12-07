#ifndef Validation_RecoParticleFlow_PFClusterTruthGraphUtils_h
#define Validation_RecoParticleFlow_PFClusterTruthGraphUtils_h

#include <cstdint>
#include <span>

#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "Validation/TruthInfo/interface/CandidateTruthMatching.h"

namespace pfclustertruth {

  // A split cluster is "brem/conversion" when its best particle is a strict descendant of the split object.
  [[nodiscard]] inline bool isBremOrConversion(truth::Graph const& graph, uint32_t object, uint32_t bestParticle) {
    return bestParticle != object &&
           truth::candidate::hasAncestorIn(graph, bestParticle, std::span<const uint32_t>(&object, 1));
  }

}  // namespace pfclustertruth

#endif
