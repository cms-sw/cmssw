#ifndef FWCore_ServiceRegistry_ModuleCallingContext_h
#define FWCore_ServiceRegistry_ModuleCallingContext_h

/**\class edm::ModuleCallingContext

 Description: This is intended primarily to be passed to
Services as an argument to their callback functions.

 Usage:


*/
//
// Original Author: W. David Dagenhart
//         Created: 7/11/2013

#include "FWCore/ServiceRegistry/interface/ParentContext.h"

#include <iosfwd>
#include <cstdint>

namespace cms {
  class Exception;
}
namespace edm {

  class GlobalContext;
  class InternalContext;
  class ModuleDescription;
  class PlaceInPathContext;
  class StreamContext;

  class ModuleCallingContext {
  public:
    typedef ParentContext::Type Type;

    enum class State {
      kPrefetching,     // prefetching products before starting to run
      kRunning,         // module actually running
      kFinishedPassed,  // finished and gave the transition a pass result
      kFinishedFailed,  // finished and gave the transition a fail result
      kException,       // finished and threw an exception
      kInvalid
    };

    ModuleCallingContext(ModuleDescription const* moduleDescription) noexcept;

    ModuleCallingContext(ModuleDescription const* moduleDescription,
                         std::uintptr_t id,
                         State state,
                         ParentContext const& parent,
                         ModuleCallingContext const* previousOnThread) noexcept;

    void setContext(State state, ParentContext const& parent, ModuleCallingContext const* previousOnThread) noexcept;

    void setState(State state) noexcept { state_ = state; }

    void setCallID(std::uintptr_t id) noexcept { id_ = id; }

    ModuleDescription const* moduleDescription() const noexcept { return moduleDescription_; }
    State state() const noexcept { return state_; }
    Type type() const noexcept { return parent_.type(); }
    /** Returns a unique id for this module to differentiate possibly concurrent calls to the module.
        The value returned may be large so not appropriate for an index lookup.
        For ordinary transition calls, the value is the corresponding edm::TransitionAction.
        For event transforms, it is edm::TransitionAction::NumberOfTransitions plus the transform index.
        Lifecycle calls without a transition action normally use 0; looper EventSetup callbacks use
        their lookup action.
    */
    std::uintptr_t callID() const noexcept { return id_; }
    ParentContext const& parent() const noexcept { return parent_; }
    ModuleCallingContext const* moduleCallingContext() const { return parent_.moduleCallingContext(); }
    PlaceInPathContext const* placeInPathContext() const { return parent_.placeInPathContext(); }
    StreamContext const* streamContext() const { return parent_.streamContext(); }
    GlobalContext const* globalContext() const { return parent_.globalContext(); }
    InternalContext const* internalContext() const { return parent_.internalContext(); }

    // These functions will iterate up a series of linked context objects
    // to find the StreamContext or GlobalContext at the top of the series.
    // Throws if the top context object does not have that type.
    StreamContext const* getStreamContext() const noexcept(false);
    GlobalContext const* getGlobalContext() const noexcept(false);

    // This function will iterate up a series of linked context objects to
    // find the highest level ModuleCallingContext. It will often return a
    // pointer to itself.
    ModuleCallingContext const* getTopModuleCallingContext() const noexcept;

    // Returns the number of ModuleCallingContexts above this ModuleCallingContext
    // in the series of linked context objects.
    unsigned depth() const noexcept;

    ModuleCallingContext const* previousModuleOnThread() const noexcept { return previousModuleOnThread_; }

  private:
    ModuleCallingContext const* previousModuleOnThread_;
    ModuleDescription const* moduleDescription_;
    ParentContext parent_;
    std::uintptr_t id_;
    State state_;
  };

  struct ModuleCallingContextSentry {
    explicit ModuleCallingContextSentry(ModuleCallingContext& mcc) noexcept : mcc_(mcc) {}
    ~ModuleCallingContextSentry() noexcept {
      if (mcc_.state() != ModuleCallingContext::State::kFinishedPassed and
          mcc_.state() != ModuleCallingContext::State::kFinishedFailed) {
        mcc_.setState(ModuleCallingContext::State::kException);
      }
    }
    ModuleCallingContextSentry(ModuleCallingContextSentry const&) = delete;
    ModuleCallingContextSentry& operator=(ModuleCallingContextSentry const&) = delete;
    ModuleCallingContextSentry(ModuleCallingContextSentry&&) = delete;
    ModuleCallingContextSentry& operator=(ModuleCallingContextSentry&&) = delete;

    void finished(bool passed) noexcept {
      mcc_.setState(passed ? ModuleCallingContext::State::kFinishedPassed
                           : ModuleCallingContext::State::kFinishedFailed);
    }

  private:
    ModuleCallingContext& mcc_;
  };

  void exceptionContext(cms::Exception&, ModuleCallingContext const&);
  std::ostream& operator<<(std::ostream&, ModuleCallingContext const&);
}  // namespace edm
#endif
