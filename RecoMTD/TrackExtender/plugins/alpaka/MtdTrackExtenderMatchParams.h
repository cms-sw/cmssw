#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMatchParams_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMatchParams_h

// The parameters of the MTD track extension kernels, passed by value: the MTDHitMatcher cuts (from the
// configuration), the BTL navigation (from the MTD reconstruction geometry) and the per-layer numbers of the event.

#include <array>

#include "MtdTrackExtenderInputSoA.h"

namespace mtdtrackextender {

  struct MatchParams {
    float btlChi2Cut, btlTimeChi2Cut, etlChi2Cut, etlTimeChi2Cut;
    float estimatorMaxChi2;  // 500: candidates above this are ignored (legacy estimator)
    float nSigmaWindow;      // half-size of the search window in track sigmas (legacy: 10)
    float bsTimeSpread;      // 0.2 ns
    // per layer, measured from the hits of the event on the host
    std::array<float, kNumLayers> layerRef;     // BTL: mean module radius; ETL: mean module z
    std::array<float, kNumLayers> layerSpread;  // max |r - ref| (BTL) or |z - ref| (ETL) of the modules
    std::array<float, kNumLayers> maxHitErr;    // max sqrt(hit local error) in the layer
    float btlHalfLength;                        // BTL layer cylinder: half-length and half-thickness
    float btlHalfThickness;
    int btlNumRods;  // rod bin finder (PeriodicBinFinderInPhi)
    float btlRodPhiOffset, btlRodPhiStep;
    bool btlRodsOverlap;   // PhiBorderFinder::isPhiOverlapping
    bool btlRodsPeriodic;  // PhiBorderFinder::isPhiPeriodic (else the general bin finder on the borders)
  };

}  // namespace mtdtrackextender

#endif
