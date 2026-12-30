#ifndef DataFormats_FTLRecHit_interface_ETLBaseRecHit_h
#define DataFormats_FTLRecHit_interface_ETLBaseRecHit_h

#include <cstdint>

#include "DataFormats/DetId/interface/DetId.h"

namespace etlrechit {

  // array-of-structures counterpart of ETLBaseRecHitSoA: same fields and units
  class ETLBaseRecHit {
  public:
    /**
     @short key to sort the collection
  */
    typedef DetId key_type;

    ETLBaseRecHit() : detId_(), row_(0), column_(0), toa_(0.f), tot_(0.f), flags_(0) {}

    ETLBaseRecHit(DetId detId, uint8_t row, uint8_t column, float toa, float tot, uint8_t flags)
        : detId_(detId), row_(row), column_(column), toa_(toa), tot_(tot), flags_(flags) {}

    DetId const& detId() const { return detId_; }
    uint8_t row() const { return row_; }
    uint8_t column() const { return column_; }
    float toa() const { return toa_; }
    float tot() const { return tot_; }
    uint8_t flags() const { return flags_; }

    // needed for sorting in SortedCollection
    DetId const& id() const { return detId_; }

  private:
    DetId detId_;
    uint8_t row_;
    uint8_t column_;
    float toa_;
    float tot_;
    uint8_t flags_;
  };

}  // namespace etlrechit
#endif  // DataFormats_FTLRecHit_interface_ETLBaseRecHit_h
