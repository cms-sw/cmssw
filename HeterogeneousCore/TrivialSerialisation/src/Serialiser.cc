#include "FWCore/Utilities/interface/EDMException.h"

namespace ngt::detail {

  void throwEmptyWrapperError() {
    throw edm::Exception(edm::errors::LogicError) << "Attempt to access an empty Wrapper";
  }

}  // namespace ngt::detail
