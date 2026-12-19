#include "FWCore/Framework/interface/InputProcessBlockForOutput.h"
#include "FWCore/Framework/interface/ProcessBlockPrincipal.h"

namespace edm {
  InputProcessBlockForOutput::InputProcessBlockForOutput(ProcessBlockPrincipal const& pbp,
                                                         ModuleDescription const& md,
                                                         ModuleCallingContext const* mcc,
                                                         bool isAtEnd)
      : OccurrenceForOutput(pbp, md, mcc, isAtEnd), processName_(&pbp.processName()) {}

  InputProcessBlockForOutput::~InputProcessBlockForOutput() {}

}  // namespace edm
