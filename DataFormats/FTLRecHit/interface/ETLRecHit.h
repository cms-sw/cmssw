#ifndef DataFormats_FTLRecHit_interface_ETLRecHit_h
#define DataFormats_FTLRecHit_interface_ETLRecHit_h

#include <cstdint>

#include "DataFormats/DetId/interface/DetId.h"

namespace etlrechit {

  // array-of-structures counterpart of ETLRecHitSoA: same fields and units
  class ETLRecHit {
  public:
    /**
     @short key to sort the collection
  */
    typedef DetId key_type;

    ETLRecHit() : detId_(), row_(0), column_(0), toa_(0.f), tot_(0.f), toa_error_(0.f), flags_(0) {}

    ETLRecHit(DetId detId, uint8_t row, uint8_t column, float toa, float tot, float toa_error, uint8_t flags)
        : detId_(detId), row_(row), column_(column), toa_(toa), tot_(tot), toa_error_(toa_error), flags_(flags) {}

    DetId const& detId() const { return detId_; }
    uint8_t row() const { return row_; }
    uint8_t column() const { return column_; }
    float toa() const { return toa_; }
    float tot() const { return tot_; }
    float toa_error() const { return toa_error_; }
    uint8_t flags() const { return flags_; }

    // needed for sorting in SortedCollection
    DetId const& id() const { return detId_; }

  private:
    DetId detId_;
    uint8_t row_;
    uint8_t column_;
    float toa_;
    float tot_;
    float toa_error_;
    uint8_t flags_;
  };

}  // namespace etlrechit
#endif  // DataFormats_FTLRecHit_interface_ETLRecHit_h
