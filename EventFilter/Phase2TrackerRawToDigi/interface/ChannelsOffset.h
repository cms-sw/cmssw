#ifndef EventFilter_Phase2TrackerRawToDigi_ChannelsOffset_H
#define EventFilter_Phase2TrackerRawToDigi_ChannelsOffset_H

// Class to store the payload offsets of the various channels from the raw data
// as from the current outer tracker data format

#include "EventFilter/Phase2TrackerRawToDigi/interface/Phase2DAQFormatSpecification.h"
#include "EventFilter/Phase2TrackerRawToDigi/interface/Phase2TrackerSpecifications.h"
#include "FWCore/Utilities/interface/Exception.h"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

/**
 * @brief: ChannelsOffset Object, abstraction of the offset section (see link below)
 * https://docs.google.com/spreadsheets/d/1RHZFqeHCoJhRaAfaKEO1Gx6U6c1Y3tRGhL_aSbZQROY/edit?gid=848990903#gid=848990903
 * for the Phase 2 Outer Tracker DAQ.
 */

class ChannelsOffset {
public:
  std::vector<uint32_t> values_;
  std::vector<uint16_t> offsetMap_{std::vector<uint16_t>(Phase2TrackerSpecifications::CICs_PER_SLINK, 0)};

  void setValue(std::vector<uint32_t>& newValues) {
    values_ = newValues;
    fillOffsetMap();
  }

  void printValues() const {
    for (size_t i = 0; i < offsetMap_.size(); ++i) {
      std::cout << "ChannelsOffset[" << i << "]: " << offsetMap_[i] << "   "
                << std::bitset<Phase2DAQFormatSpecification::N_BITS_PER_WORD>(offsetMap_[i]) << std::endl;
    }
  }
  void printValue(size_t i) const {
    std::cout << "ChannelsOffset[" << i << "]: " << offsetMap_[i] << "   "
              << std::bitset<Phase2DAQFormatSpecification::N_BITS_PER_WORD>(offsetMap_[i]) << std::endl;
  }

  void fillOffsetMap() {
    // channel 0 offset is always 0
    offsetMap_[0] = static_cast<uint16_t>(0);
    for (size_t i = 1; i < Phase2TrackerSpecifications::CICs_PER_SLINK; ++i) {
      offsetMap_[i] = static_cast<uint16_t>((values_[i - 1]) & 0xFFFF);
    }
  }

  uint16_t getOffsetForChannel(unsigned int iChannel) {
    if (iChannel >= Phase2TrackerSpecifications::CICs_PER_SLINK) {
      throw cms::Exception("ChannelsOffset") << " iChannel " << iChannel << " too high";
    }
    return offsetMap_[iChannel];
  }

  void printMap() const {
    for (size_t i = 0; i < offsetMap_.size(); ++i) {
      std::cout << "offsetMap[" << i << "]: " << offsetMap_[i] << std::endl;
    }
  }
};

#endif
