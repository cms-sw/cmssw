#ifndef FWCore_Utilities_TransitionAction_h
#define FWCore_Utilities_TransitionAction_h
/*----------------------------------------------------------------------

TransitionAction: The allowed framework transition actions

----------------------------------------------------------------------*/
#include "FWCore/Utilities/interface/BranchType.h"
#include <type_traits>

namespace edm {
  enum class TransitionAction {
    Event,
    BeginLuminosityBlock,
    EndLuminosityBlock,
    BeginRun,
    EndRun,
    BeginProcessBlock,
    EndProcessBlock,
    AccessInputProcessBlock,
    NumberOfTransitions,
    NumberOfEventSetupTransitions = BeginProcessBlock
  };

  constexpr unsigned int kNumberOfEventSetupTransitions =
      static_cast<unsigned int>(TransitionAction::NumberOfEventSetupTransitions);

  // Useful for converting a TransitionAction to the branch type used for product lookup.
  constexpr BranchType convertToBranchType(TransitionAction iValue) {
    constexpr BranchType branches[] = {InEvent, InLumi, InLumi, InRun, InRun, InProcess, InProcess, InProcess};
    return branches[static_cast<std::underlying_type<TransitionAction>::type>(iValue)];
  }

  constexpr TransitionAction convertToTransition(BranchType iValue) {
    constexpr TransitionAction trans[] = {TransitionAction::Event,
                                          TransitionAction::BeginLuminosityBlock,
                                          TransitionAction::BeginRun,
                                          TransitionAction::BeginProcessBlock};
    return trans[iValue];
  }

  constexpr bool isEndTransition(TransitionAction iValue) {
    return iValue == TransitionAction::EndLuminosityBlock or iValue == TransitionAction::EndRun or
           iValue == TransitionAction::EndProcessBlock;
  }

}  // namespace edm
#endif
