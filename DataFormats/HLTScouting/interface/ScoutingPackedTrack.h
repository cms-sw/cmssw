#ifndef DataFormats_HLTScouting_ScoutingPackedTrack_h
#define DataFormats_HLTScouting_ScoutingPackedTrack_h

#include <cstdint>

namespace hlt {
  // A general track with reduced-precision members and, folded in, the PF candidate built on
  // it. A candidate is folded into its track only if its eta and phi are those of the track
  // within a tolerance of the producer (1e-3, the size of the 12-bit rounding of the
  // candidate direction in HLT-NANO) and if no earlier candidate is stored on the same
  // track; any other candidate is a hlt::ScoutingCandidate. If particle flow came to give
  // many candidates a direction of their own, storing the difference of direction here
  // would be the better layout.
  // Mantissa bits are quoted in the comments; "full" means no reduction.
  //
  // This is NOT the content of the hltGeneralTrack and hltPFCandidate tables of HLT-NANO.
  // With respect to them:
  //  - dropped, not recoverable: the track time t0 (0 for all the tracks of the sample
  //    studied); the mass of the candidate (the nominal one of the particle type is meant,
  //    which is not what PF stores for the charged hadrons in HGCAL); the link to the track
  //    of the candidates not stored on it; the order of the candidates;
  //  - dropped, recoverable from what is kept and the beam spot: the reference point
  //    (vx, vy, vz), to the extent that it is the point of closest approach to the beam spot
  //    in the transverse plane, and the impact parameters dXY and dZ with respect to the
  //    origin; the charge of the candidate (from pdgId);
  //  - precision reduced with respect to NANO: eta and phi (full -> 16 bits), chi2 (full ->
  //    8), and the pt of the candidates without a track (full -> 12);
  //  - precision increased with respect to NANO: dxyBS (7 -> 12 bits), dzBS (7 -> 16).
  struct ScoutingPackedTrack {
    float pt = 0;     // full
    float eta = 0;    // 16
    float phi = 0;    // 16
    float dxyBS = 0;  // 12, transverse impact parameter with respect to the beam spot
    float dzBS = 0;   // 16, longitudinal impact parameter with respect to the beam spot
    float chi2 = 0;   // 8
    float ndof = 0;   // full
    int8_t charge = 0;
    uint8_t nPixelHits = 0;
    uint8_t nTrkLays = 0;
    // PF candidate on this track: pdgId is 0 if there is none
    int16_t pdgId = 0;
    float ptRatio = 1;  // full, candidate pt / track pt (exactly 1 when PF uses the track momentum)
  };
}  // namespace hlt

#endif
