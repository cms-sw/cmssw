#ifndef DataFormats_HLTScouting_ScoutingMuon_h
#define DataFormats_HLTScouting_ScoutingMuon_h

#include <cstdint>

namespace hlt {
  // hltMuon (all floats full precision)
  struct ScoutingMuon {
    float pt = 0;
    float eta = 0;
    float phi = 0;
    float dXY = 0;
    float dZ = 0;
    float t0 = 0;
    int16_t nPixelHits = 0;
    int16_t nTrkLays = 0;
    int16_t nMuHits = 0;
  };
}  // namespace hlt

#endif
