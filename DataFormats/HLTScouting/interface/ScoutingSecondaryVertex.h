#ifndef DataFormats_HLTScouting_ScoutingSecondaryVertex_h
#define DataFormats_HLTScouting_ScoutingSecondaryVertex_h

#include <cstdint>

namespace hlt {
  // hltSecondaryVertex
  struct ScoutingSecondaryVertex {
    float dlen = 0;     // 10
    float dlenSig = 0;  // 10
    float dxy = 0;      // 10
    float dxySig = 0;   // 10
    float pAngle = 0;   // 10
    int16_t charge = 0;
    float x = 0;     // 10
    float y = 0;     // 10
    float z = 0;     // 14
    float ndof = 0;  // 8
    float chi2 = 0;  // 8
    uint8_t ntracks = 0;
    uint8_t isGood = 0;
    float pt = 0;    // 10
    float eta = 0;   // 12
    float phi = 0;   // 12
    float mass = 0;  // 10
  };
}  // namespace hlt

#endif
