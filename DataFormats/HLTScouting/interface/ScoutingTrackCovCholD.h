#ifndef DataFormats_HLTScouting_ScoutingTrackCovCholD_h
#define DataFormats_HLTScouting_ScoutingTrackCovCholD_h

#include <cstdint>

namespace hlt {
  // Cholesky form: the five uncertainties sI = sqrt(covariance(I, I)) and the Cholesky factor
  // L of the correlation matrix, R = L L^T, whose rows have unit length.
  //  - Off-diagonal elements lIJ (I > J): integers, l = round(L * (2^(bits - 1) - 1)).
  //  - Diagonal elements dI = L(I, I), I = 1..4: either stored as floats, or left to the
  //    unit length of the rows, in which case they are stored as 0. The diagonal is the
  //    uncertainty of each parameter once the previous ones are fixed, relative to its total
  //    uncertainty: it is small for strongly correlated parameters, where a float keeps its
  //    relative precision and the implied value does not.
  //  - The diagonal is never smaller than a floor, a choice of the producer like the number
  //    of bits of each group of members. The rows are normalised at unpacking.
  // The data is not self-describing: the bits of the off-diagonal elements and the floor
  // are needed to unpack (ScoutingCovariance.h) and are known only from the
  // configuration of the producer.
  // With a positive floor the unpacked matrix is positive-definite in exact arithmetic for
  // any content. Whether it stays so when its elements are rounded to 32-bit floats, as in a
  // reco::Track, depends on how close to singular it is, i.e. on the floor and on the
  // precision of the stored members.
  struct ScoutingTrackCovCholD {
    float s0 = 0;
    float s1 = 0;
    float s2 = 0;
    float s3 = 0;
    float s4 = 0;
    float d1 = 0;
    float d2 = 0;
    float d3 = 0;
    float d4 = 0;
    int16_t l10 = 0;
    int16_t l20 = 0;
    int16_t l21 = 0;
    int16_t l30 = 0;
    int16_t l31 = 0;
    int16_t l32 = 0;
    int16_t l40 = 0;
    int16_t l41 = 0;
    int16_t l42 = 0;
    int16_t l43 = 0;
  };
}  // namespace hlt

#endif
