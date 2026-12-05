#ifndef DataFormats_HLTScouting_ScoutingGsfTrack_h
#define DataFormats_HLTScouting_ScoutingGsfTrack_h

#include <cstdint>

namespace hlt {
  // hltGsfTrackUnseeded (all floats full precision)
  struct ScoutingGsfTrack {
    float pt = 0;
    float p = 0;
    float eta = 0;
    float phi = 0;
    int32_t charge = 0;
    float vx = 0;
    float vy = 0;
    float vz = 0;
    int32_t nhits = 0;
    float ptMode = 0;
    float ptModeError = 0;
    float pxMode = 0;
    float pyMode = 0;
    float pzMode = 0;
    float pMode = 0;
    float etaMode = 0;
    float etaModeError = 0;
    float phiMode = 0;
    float phiModeError = 0;
    int32_t chargeMode = 0;
    float lambdaMode = 0;
    float lambdaModeError = 0;
    float thetaMode = 0;
    float thetaModeError = 0;
    float qoverpMode = 0;
    float qoverpModeError = 0;
  };
}  // namespace hlt

#endif
