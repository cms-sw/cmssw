#ifndef DataFormats_HLTScouting_ScoutingPhoton_h
#define DataFormats_HLTScouting_ScoutingPhoton_h

#include <cstdint>

namespace hlt {
  // hltPhoton (all floats 10 bits)
  struct ScoutingPhoton {
    float pt = 0;
    float eta = 0;
    float phi = 0;
    float m = 0;
    float sigmaIetaIeta = 0;
    float hOverE = 0;
    float ecalIso = 0;
    float hcalIso = 0;
    float r9 = 0;
    float sMin = 0;
    float sMaj = 0;
    uint32_t seedId = 0;
  };
}  // namespace hlt

#endif
