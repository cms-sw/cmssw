#ifndef DataFormats_HLTScouting_ScoutingVertex_h
#define DataFormats_HLTScouting_ScoutingVertex_h

#include <cstdint>

namespace hlt {
  // hltPrimaryVertex, hltPixelVertex
  struct ScoutingVertex {
    float ndof = 0;    // 8
    float chi2 = 0;    // 8
    float x = 0;       // 10
    float y = 0;       // 10
    float z = 0;       // 16
    float xError = 0;  // 10
    float yError = 0;  // 10
    float zError = 0;  // 16
    uint8_t isGood = 0;
    int16_t nTracks = 0;
    float score = 0;   // 8
    float sumpt2 = 0;  // 10
    float sumpx = 0;   // 10
    float sumpy = 0;   // 10
  };
}  // namespace hlt

#endif
