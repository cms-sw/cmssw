#ifndef DataFormats_Framework_ProcessHistoryID_h
#define DataFormats_Framework_ProcessHistoryID_h

#include "DataFormats/Framework/interface/HashedTypes.h"
#include "DataFormats/Framework/interface/Hash.h"

namespace edm {
  typedef Hash<ProcessHistoryType> ProcessHistoryID;
}

#endif
