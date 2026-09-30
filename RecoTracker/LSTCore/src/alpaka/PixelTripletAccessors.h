#ifndef RecoTracker_LSTCore_src_alpaka_PixelTripletAccessors_h
#define RecoTracker_LSTCore_src_alpaka_PixelTripletAccessors_h

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/PixelTripletsSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // The Params_T3::kHits hits of the T3 of a pT3, which follow its pLS hits.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE unsigned int const* pixelTripletT3Hits(PixelTripletsConst pixelTriplets,
                                                                        unsigned int pixelTripletIndex) {
    return pixelTriplets.hitIndices()[pixelTripletIndex].data() + Params_pLS::kHits;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
