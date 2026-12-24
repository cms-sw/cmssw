#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMatchParams_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMatchParams_h

// The parameters of the MTD track extension kernels, passed by value: the MTDHitMatcher cuts (from the
// configuration), the navigation (from the MTD reconstruction geometry) and the per-layer numbers of the event.

#include <array>

#include "MtdTrackExtenderInputSoA.h"

namespace mtdtrackextender {

  struct MatchParams {
    float btlChi2Cut, btlTimeChi2Cut, etlChi2Cut, etlTimeChi2Cut;
    float estimatorMaxChi2;    // 500: candidates above this are ignored (legacy estimator)
    float nSigmaWindow;        // half-size of the search window in track sigmas (legacy: 10)
    float bsTimeSpread;        // 0.2 ns
    bool pathErrorInSigmaTof;  // add the error of the gap path to sigma(TOF) (not in the legacy)
    // from the MTD navigation (MTD reconstruction geometry)
    float btlRadius;  // BTL layer cylinder: radius, half-length and half-thickness
    // ETL: the disc of the legacy compatibility test (indexed by layer, 0 unused): front face z, inner and outer
    // radius, half-thickness
    std::array<float, kNumLayers> discFrontZ, discRMin, discRMax, discHalfThickness;
    float btlHalfLength;
    float btlHalfThickness;
    int btlNumRods;  // rod bin finder (PeriodicBinFinderInPhi)
    float btlRodPhiOffset, btlRodPhiStep;
    bool btlRodsOverlap;   // PhiBorderFinder::isPhiOverlapping
    bool btlRodsPeriodic;  // PhiBorderFinder::isPhiPeriodic (else the general bin finder on the borders)
  };

}  // namespace mtdtrackextender

#endif
