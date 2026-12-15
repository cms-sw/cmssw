#ifndef FWCore_Utilities_BranchType_h
#define FWCore_Utilities_BranchType_h
/*----------------------------------------------------------------------

BranchType: The type of a Branch (Event, LuminosityBlock, Run, or ProcessBlock)

----------------------------------------------------------------------*/

namespace edm {
  // Note: These enum values are used as subscripts for a fixed size array, so they must not change.
  enum BranchType { InEvent = 0, InLumi = 1, InRun = 2, InProcess = 3, NumBranchTypes };

  // Require explicit specialization of this template.  This is used to get the BranchType for a given transition.
  // The required constexpr member is 'value' and must be of type BranchType.
  template <typename TR>
  struct BranchTypeForTransition {
    static constexpr BranchType value = NumBranchTypes;
  };

  template <typename TR>
  inline constexpr BranchType BranchTypeForTransition_v = BranchTypeForTransition<TR>::value;

  namespace gettoken {
    struct DefaultTransition;
  }  // namespace gettoken
  template <>
  struct BranchTypeForTransition<gettoken::DefaultTransition> {
    static constexpr BranchType value = InEvent;
  };
}  // namespace edm
#endif
