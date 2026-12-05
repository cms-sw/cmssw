#ifndef DataFormats_HLTScouting_ScoutingBeamSpot_h
#define DataFormats_HLTScouting_ScoutingBeamSpot_h

#include <cstdint>

namespace hlt {
  // Beam spot position, once per event: the impact parameters of the packed tracks refer
  // to it. NaN if the event has no beam spot.
  struct ScoutingBeamSpot {
    float x0 = 0;
    float y0 = 0;
    float z0 = 0;
  };
}  // namespace hlt

#endif
