#ifndef DataFormats_HLTScouting_ScoutingPackedTrack_h
#define DataFormats_HLTScouting_ScoutingPackedTrack_h

#include "DataFormats/HLTScouting/interface/ScoutingPacking.h"

#include <cstdint>

namespace hlt {
  // A general track with reduced-precision members and, folded in, the PF candidate built on
  // it. A candidate is folded into its track only if its eta and phi are those of the track
  // within a tolerance of the producer (1e-3, the size of the 12-bit rounding of the
  // candidate direction in HLT-NANO) and if no earlier candidate is stored on the same
  // track; any other candidate is a hlt::ScoutingCandidate. If particle flow came to give
  // many candidates a direction of their own, storing the difference of direction here
  // would be the better layout.
  // Precision: "N bits" is a float with an N-bit mantissa; chi2 / ndof is a fixed-step
  // integer (ScoutingPacking.h), read with the accessors.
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
  //  - precision reduced with respect to NANO: pt (full -> 12 bits); eta and phi (full ->
  //    16 bits); chi2 (full -> chi2 / ndof in steps of 0.05, saturated at 12.75); the pt of
  //    the candidates (full -> 12 bits, also through ptRatio);
  //  - precision increased with respect to NANO: dxyBS (7 -> 12 bits), dzBS (7 -> 16).
  struct ScoutingPackedTrack {
    float pt = 0;                // 12 bits
    float eta = 0;               // 16 bits
    float phi = 0;               // 16 bits
    float dxyBS = 0;             // 12 bits, transverse impact parameter with respect to the beam spot
    float dzBS = 0;              // 16 bits, longitudinal impact parameter with respect to the beam spot
    uint8_t normChi2Packed = 0;  // hlt::packing::packNormChi2
    uint8_t ndof = 0;            // a whole number for these tracks; saturated at 255
    int8_t charge = 0;
    uint8_t nPixelHits = 0;
    uint8_t nTrkLays = 0;
    // PF candidate on this track: pdgId is 0 if there is none
    int16_t pdgId = 0;
    float ptRatio = 1;  // 12 bits, candidate pt / track pt (exactly 1 when PF uses the track momentum)

    float normalizedChi2() const { return packing::unpackNormChi2(normChi2Packed); }
    float chi2() const { return normalizedChi2() * ndof; }
  };
}  // namespace hlt

#endif
