#ifndef DataFormats_FTLRecHit_interface_BTLRecHit_h
#define DataFormats_FTLRecHit_interface_BTLRecHit_h

#include <cstdint>

#include "DataFormats/DetId/interface/DetId.h"

namespace btlrechit {

  // array-of-structures counterpart of BTLRecHitSoA: same fields and units
  class BTLRecHit {
  public:
    /**
     @short key to sort the collection
  */
    typedef DetId key_type;

    BTLRecHit()
        : detId_(),
          row_(0),
          time1_(0.f),
          time2_(0.f),
          energy_(0.f),
          position_(0.f),
          time1_error_(0.f),
          position_error_(0.f),
          flags_(0) {}

    BTLRecHit(DetId detId,
              uint8_t row,
              float time1,
              float time2,
              float energy,
              float position,
              float time1_error,
              float position_error,
              uint8_t flags)
        : detId_(detId),
          row_(row),
          time1_(time1),
          time2_(time2),
          energy_(energy),
          position_(position),
          time1_error_(time1_error),
          position_error_(position_error),
          flags_(flags) {}

    DetId const& detId() const { return detId_; }
    uint8_t row() const { return row_; }
    float time1() const { return time1_; }
    float time2() const { return time2_; }
    float energy() const { return energy_; }
    float position() const { return position_; }
    float time1_error() const { return time1_error_; }
    float position_error() const { return position_error_; }
    uint8_t flags() const { return flags_; }

    // needed for sorting in SortedCollection
    DetId const& id() const { return detId_; }

  private:
    DetId detId_;
    uint8_t row_;
    float time1_;
    float time2_;
    float energy_;
    float position_;
    float time1_error_;
    float position_error_;
    uint8_t flags_;
  };

}  // namespace btlrechit
#endif  // DataFormats_FTLRecHit_interface_BTLRecHit_h
