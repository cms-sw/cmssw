#ifndef DataFormats_FTLRecHit_interface_BTLBaseRecHit_h
#define DataFormats_FTLRecHit_interface_BTLBaseRecHit_h

#include <cstdint>

#include "DataFormats/DetId/interface/DetId.h"

namespace btlrechit {

  // array-of-structures counterpart of BTLBaseRecHitSoA: same fields and units
  class BTLBaseRecHit {
  public:
    /**
     @short key to sort the collection
  */
    typedef DetId key_type;

    BTLBaseRecHit()
        : detId_(),
          row_(0),
          time1Plus_(0.f),
          time2Plus_(0.f),
          ampPlus_(0.f),
          idleTimePlus_(0),
          flagsPlus_(0),
          time1Minus_(0.f),
          time2Minus_(0.f),
          ampMinus_(0.f),
          idleTimeMinus_(0),
          flagsMinus_(0) {}

    BTLBaseRecHit(DetId detId,
                  uint8_t row,
                  float time1Plus,
                  float time2Plus,
                  float ampPlus,
                  uint16_t idleTimePlus,
                  uint8_t flagsPlus,
                  float time1Minus,
                  float time2Minus,
                  float ampMinus,
                  uint16_t idleTimeMinus,
                  uint8_t flagsMinus)
        : detId_(detId),
          row_(row),
          time1Plus_(time1Plus),
          time2Plus_(time2Plus),
          ampPlus_(ampPlus),
          idleTimePlus_(idleTimePlus),
          flagsPlus_(flagsPlus),
          time1Minus_(time1Minus),
          time2Minus_(time2Minus),
          ampMinus_(ampMinus),
          idleTimeMinus_(idleTimeMinus),
          flagsMinus_(flagsMinus) {}

    DetId const& detId() const { return detId_; }
    uint8_t row() const { return row_; }
    float time1Plus() const { return time1Plus_; }
    float time2Plus() const { return time2Plus_; }
    float ampPlus() const { return ampPlus_; }
    uint16_t idleTimePlus() const { return idleTimePlus_; }
    uint8_t flagsPlus() const { return flagsPlus_; }
    float time1Minus() const { return time1Minus_; }
    float time2Minus() const { return time2Minus_; }
    float ampMinus() const { return ampMinus_; }
    uint16_t idleTimeMinus() const { return idleTimeMinus_; }
    uint8_t flagsMinus() const { return flagsMinus_; }

    // needed for sorting in SortedCollection
    DetId const& id() const { return detId_; }

  private:
    DetId detId_;
    uint8_t row_;
    float time1Plus_;
    float time2Plus_;
    float ampPlus_;
    uint16_t idleTimePlus_;
    uint8_t flagsPlus_;
    float time1Minus_;
    float time2Minus_;
    float ampMinus_;
    uint16_t idleTimeMinus_;
    uint8_t flagsMinus_;
  };

}  // namespace btlrechit
#endif  // DataFormats_FTLRecHit_interface_BTLBaseRecHit_h
