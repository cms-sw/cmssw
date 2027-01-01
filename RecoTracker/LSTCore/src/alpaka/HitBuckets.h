#ifndef RecoTracker_LSTCore_src_alpaka_HitBuckets_h
#define RecoTracker_LSTCore_src_alpaka_HitBuckets_h

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Objects listed by hit index in buckets given by the low kBucketBits bits of the hit index: two objects that share a
  // hit are in the same bucket.
  struct HitBuckets {
    // Of the order of the hits listed in a dense event, so that a bucket holds few entries; few enough that the
    // one-block ScanCellCounts over the bucket counts stays short.
    static constexpr unsigned int kBucketBits = 13;
    static constexpr unsigned int kNBuckets = 1u << kBucketBits;
    ALPAKA_FN_ACC ALPAKA_FN_INLINE static unsigned int bucket(unsigned int hit) { return hit & (kNBuckets - 1); }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
