#ifndef DataFormats_HLTScouting_ScoutingIndex_h
#define DataFormats_HLTScouting_ScoutingIndex_h

#include <cstdint>

namespace hlt {
  // An index into another collection, for a list that does not run parallel to its target:
  // the tracks whose covariance is stored.
  struct ScoutingIndex {
    int32_t index = -1;
  };
}  // namespace hlt

#endif
