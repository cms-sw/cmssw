#ifndef Validation_RecoParticleFlow_ParticleMatcher_h
#define Validation_RecoParticleFlow_ParticleMatcher_h

#include <algorithm>
#include <cmath>
#include <vector>

namespace pfvalidation {

  struct ParticleMatchResult {
    std::vector<int> refToTarget;  // -1 if unmatched
    std::vector<int> targetToRef;
  };

  namespace detail {
    struct MatchCandidate {
      int iRef;
      int iTarget;
      float dR2;
    };

    // wrap into (-pi, pi]
    inline float deltaPhi(float phi1, float phi2) {
      float dphi = phi1 - phi2;
      constexpr float kPi = M_PI;
      while (dphi > kPi)
        dphi -= 2.f * kPi;
      while (dphi <= -kPi)
        dphi += 2.f * kPi;
      return dphi;
    }
  }  // namespace detail

  // PID-blind, exclusive matching: accept pairs in increasing dR, with dR < dRMax.
  // Ref and Target must provide eta() and phi().
  template <typename Ref, typename Target>
  ParticleMatchResult exclusiveMatch(const std::vector<Ref>& refs, const std::vector<Target>& targets, float dRMax) {
    ParticleMatchResult result;
    result.refToTarget.assign(refs.size(), -1);
    result.targetToRef.assign(targets.size(), -1);

    const float dR2Max = dRMax * dRMax;

    std::vector<detail::MatchCandidate> pairs;
    pairs.reserve(refs.size() * targets.size());
    for (int i = 0; i < static_cast<int>(refs.size()); ++i) {
      for (int j = 0; j < static_cast<int>(targets.size()); ++j) {
        const float dEta = refs[i].eta() - targets[j].eta();
        const float dPhi = detail::deltaPhi(refs[i].phi(), targets[j].phi());
        const float dR2 = dEta * dEta + dPhi * dPhi;
        if (dR2 < dR2Max) {
          pairs.push_back({i, j, dR2});
        }
      }
    }

    std::sort(pairs.begin(), pairs.end(), [](const detail::MatchCandidate& a, const detail::MatchCandidate& b) {
      return a.dR2 < b.dR2;
    });

    for (const auto& p : pairs) {
      if (result.refToTarget[p.iRef] == -1 && result.targetToRef[p.iTarget] == -1) {
        result.refToTarget[p.iRef] = p.iTarget;
        result.targetToRef[p.iTarget] = p.iRef;
      }
    }

    return result;
  }

}  // namespace pfvalidation

#endif
