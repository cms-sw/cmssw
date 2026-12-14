#ifndef DataFormats_Provenance_EventAux_h
#define DataFormats_Provenance_EventAux_h

#include <iosfwd>

#include "DataFormats/Framework/interface/ProcessHistoryID.h"
#include "DataFormats/DataModel/interface/EventID.h"
#include "DataFormats/DataModel/interface/Timestamp.h"

// Auxiliary event data that is persistent
// Obsolete format, used for backward compatibility only.

namespace edm {
  class EventAuxiliary;
  class EventAux {
  public:
    EventAux() : processHistoryID_(), id_(), time_(), luminosityBlockID_() {}
    ~EventAux() {}
    ProcessHistoryID processHistoryID_;
    EventID id_;
    Timestamp time_;
    LuminosityBlockNumber_t luminosityBlockID_;
  };
  void conversion(EventAux const& from, EventAuxiliary& to);
}  // namespace edm
#endif
