#ifndef EvFMicroStateService_H
#define EvFMicroStateService_H 1

#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
//#include "DataFormats/DataModel/interface/EventID.h"
//#include "DataFormats/DataModel/interface/Timestamp.h"
//#include "DataFormats/Framework/interface/ModuleDescription.h"
//#include "DataFormats/Framework/interface/ParameterSetID.h"

namespace evf {

  class MicroStateService {
  public:
    // the names of the states - some of them are never reached in an online app
    MicroStateService(const edm::ParameterSet &, edm::ActivityRegistry &);
    virtual ~MicroStateService();

  protected:
  };

}  // namespace evf

#endif
