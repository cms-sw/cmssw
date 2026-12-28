#ifndef DataFormats_HLTScouting_ScoutingCandidate_h
#define DataFormats_HLTScouting_ScoutingCandidate_h

#include <cstdint>

namespace hlt {
  // A PF candidate that is not stored on a general track (see ScoutingPackedTrack.h): the
  // neutrals, the charged candidates whose track is not a general track, and those with a
  // general track that are not stored on it, which lose the link to the track. It carries
  // its own kinematics. Mass and charge are not stored: they follow from the particle type.
  struct ScoutingCandidate {
    float pt = 0;   // 12
    float phi = 0;  // 12
    float eta = 0;  // 12
    int32_t pdgId = 0;
  };
}  // namespace hlt

#endif
