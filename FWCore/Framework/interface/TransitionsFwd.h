#ifndef FWCore_Framework_TransitionsFwd_h
#define FWCore_Framework_TransitionsFwd_h

#include "FWCore/Utilities/interface/BranchType.h"

namespace edm {
  class Event;
  class LuminosityBlock;
  class Run;
  class ProcessBlock;
  class InputProcessBlock;

  template <>
  struct BranchTypeForTransition<Event> {
    static constexpr BranchType value = InEvent;
  };

  template <>
  struct BranchTypeForTransition<LuminosityBlock> {
    static constexpr BranchType value = InLumi;
  };

  template <>
  struct BranchTypeForTransition<Run> {
    static constexpr BranchType value = InRun;
  };

  template <>
  struct BranchTypeForTransition<ProcessBlock> {
    static constexpr BranchType value = InProcess;
  };

  template <>
  struct BranchTypeForTransition<InputProcessBlock> {
    static constexpr BranchType value = InProcess;
  };

}  // namespace edm

#endif  // FWCore_Framework_TransitionsFwd_h
