#include "FWCore/ServiceRegistry/interface/ModuleConsumesInfo.h"

namespace edm {

  ModuleConsumesInfo::ModuleConsumesInfo(TypeID const& iType,
                                         char const* iLabel,
                                         char const* iInstance,
                                         char const* iProcess,
                                         BranchType iBranchType,
                                         TransitionAction iTransition,
                                         KindOfType iKindOfType,
                                         bool iSkipCurrentProcess_)
      : type_(iType),
        label_(iLabel),
        instance_(iInstance),
        process_(iProcess),
        branchType_(iBranchType),
        transition_(iTransition),
        kindOfType_(iKindOfType),
        skipCurrentProcess_(iSkipCurrentProcess_) {}
}  // namespace edm
