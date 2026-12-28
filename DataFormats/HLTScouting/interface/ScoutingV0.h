#ifndef DataFormats_HLTScouting_ScoutingV0_h
#define DataFormats_HLTScouting_ScoutingV0_h

#include <cstdint>
#include <limits>

namespace hlt {
  // hltKshort, hltLambda: a V0 candidate (K0s -> pi+ pi-, Lambda -> p pi) of the V0Producer.
  // One member per column of the HLT-NANO table, with its mantissa bits in the comments.
  // Displacements: transverse with respect to the beam spot, 3D with respect to the leading
  // primary vertex. A quantity that cannot be computed is NaN, as in the table.
  struct ScoutingV0 {
    float pt = std::numeric_limits<float>::quiet_NaN();          // 10
    float eta = std::numeric_limits<float>::quiet_NaN();         // 12
    float phi = std::numeric_limits<float>::quiet_NaN();         // 12
    float mass = std::numeric_limits<float>::quiet_NaN();        // 14
    int32_t pdgId = 0;                                           // 310: K0s, +-3122: Lambda
    float x = std::numeric_limits<float>::quiet_NaN();           // 10, vertex position
    float y = std::numeric_limits<float>::quiet_NaN();           // 10
    float z = std::numeric_limits<float>::quiet_NaN();           // 14
    float chi2 = std::numeric_limits<float>::quiet_NaN();        // 8, chi2 / ndof of the vertex
    float ndof = std::numeric_limits<float>::quiet_NaN();        // 8
    float lxy = std::numeric_limits<float>::quiet_NaN();         // 10
    float lxySig = std::numeric_limits<float>::quiet_NaN();      // 10
    float cosThetaXY = std::numeric_limits<float>::quiet_NaN();  // 12
    float l3d = std::numeric_limits<float>::quiet_NaN();         // 10
    float l3dSig = std::numeric_limits<float>::quiet_NaN();      // 10
    float cosTheta3D = std::numeric_limits<float>::quiet_NaN();  // 12
    // daughters: kinematics, index into the general tracks (-1 if unavailable), hits, and
    // transverse impact parameter significance with respect to the beam spot
    float posPt = std::numeric_limits<float>::quiet_NaN();   // 10
    float posEta = std::numeric_limits<float>::quiet_NaN();  // 12
    float posPhi = std::numeric_limits<float>::quiet_NaN();  // 12
    int16_t posTrkIdx = -1;
    uint8_t posNPixelHits = 0;
    uint8_t posNStripHits = 0;
    float posIPSigXY = std::numeric_limits<float>::quiet_NaN();  // 10
    float negPt = std::numeric_limits<float>::quiet_NaN();       // 10
    float negEta = std::numeric_limits<float>::quiet_NaN();      // 12
    float negPhi = std::numeric_limits<float>::quiet_NaN();      // 12
    int16_t negTrkIdx = -1;
    uint8_t negNPixelHits = 0;
    uint8_t negNStripHits = 0;
    float negIPSigXY = std::numeric_limits<float>::quiet_NaN();  // 10
  };
}  // namespace hlt

#endif
