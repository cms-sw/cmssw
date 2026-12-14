#ifndef DataFormats_Framework_ProcessConfigurationID_h
#define DataFormats_Framework_ProcessConfigurationID_h

#include "DataFormats/Framework/interface/HashedTypes.h"
#include "DataFormats/Framework/interface/Hash.h"

namespace edm {
  typedef Hash<ProcessConfigurationType> ProcessConfigurationID;
}

#endif
