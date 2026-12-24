/*----------------------------------------------------------------------
----------------------------------------------------------------------*/

#include "DataFormats/Provenance/interface/LuminosityBlockID.h"
#include "FWCore/Framework/interface/LuminosityBlockPrincipal.h"
#include "FWCore/Framework/interface/RunPrincipal.h"
#include "FWCore/Framework/interface/ModuleContextSentry.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/ServiceRegistry/interface/GlobalContext.h"
#include "FWCore/ServiceRegistry/interface/ModuleCallingContext.h"
#include "FWCore/ServiceRegistry/interface/ParentContext.h"
#include "FWCore/ServiceRegistry/interface/ServiceRegistry.h"
#include "FWCore/Concurrency/interface/WaitingTaskHolder.h"
#include "FWCore/Concurrency/interface/FunctorTask.h"
#include "FWCore/Utilities/interface/LuminosityBlockIndex.h"
#include "FWCore/Utilities/interface/make_sentry.h"

#include "FWCore/Framework/interface/OutputModuleCommunicatorT.h"

#include "FWCore/Framework/interface/global/OutputModuleBase.h"
#include "FWCore/Framework/interface/one/OutputModuleBase.h"
#include "FWCore/Framework/interface/limited/OutputModuleBase.h"
#include "FWCore/Utilities/interface/ConvertException.h"
#include "FWCore/Utilities/interface/SignalSentry.h"
#include "FWCore/Utilities/interface/TransitionAction.h"
#include "FWCore/Utilities/interface/thread_safety_macros.h"

namespace {

  template <typename F>
  void async(edm::one::OutputModuleBase& iMod, oneapi::tbb::task_group& iGroup, F&& iFunc) {
    iMod.sharedResourcesAcquirer().serialQueueChain().push(iGroup, std::move(iFunc));
  }

  template <typename F>
  void async(edm::limited::OutputModuleBase& iMod, oneapi::tbb::task_group& iGroup, F&& iFunc) {
    iMod.queue().push(iGroup, std::move(iFunc));
  }

  template <typename F>
  void async(edm::global::OutputModuleBase&, oneapi::tbb::task_group& iGroup, F iFunc) {
    //NOTE, need the functor since group can not run a 'mutable' lambda
    auto t = edm::make_functor_task(iFunc);
    iGroup.run([t]() {
      edm::TaskSentry s(t);
      t->execute();
    });
  }
}  // namespace

namespace edm {

  template <typename T>
  void OutputModuleCommunicatorT<T>::closeFile() {
    module().doCloseFile();
  }

  template <typename T>
  bool OutputModuleCommunicatorT<T>::shouldWeCloseFile() const {
    return module().shouldWeCloseFile();
  }

  template <typename T>
  void OutputModuleCommunicatorT<T>::openFile(edm::FileBlock const& fb) {
    module().doOpenFile(fb);
  }

  template <typename T>
  void OutputModuleCommunicatorT<T>::writeProcessBlockAsync(WaitingTaskHolder iTask,
                                                            ProcessBlockPrincipal const& processBlockPrincipal,
                                                            PrincipalCache::ProcessBlockType processBlockType,
                                                            ProcessContext const* processContext,
                                                            ActivityRegistry* activityRegistry) noexcept {
    auto token = ServiceRegistry::instance().presentToken();
    GlobalContext globalContext(GlobalContext::Transition::kWriteProcessBlock,
                                LuminosityBlockID(),
                                RunIndex::invalidRunIndex(),
                                LuminosityBlockIndex::invalidLuminosityBlockIndex(),
                                Timestamp::invalidTimestamp(),
                                processContext);
    auto t = [&mod = module(),
              &processBlockPrincipal,
              processBlockType,
              globalContext,
              token,
              desc = &description(),
              activityRegistry,
              iTask]() mutable {
      std::exception_ptr ex;
      ServiceRegistry::Operate op(token);
      ParentContext parentContext(&globalContext);
      ModuleCallingContext mcc(desc);
      mcc.setCallID(static_cast<std::uintptr_t>(processBlockType == PrincipalCache::ProcessBlockType::Input
                                                    ? TransitionAction::AccessInputProcessBlock
                                                    : TransitionAction::EndProcessBlock));
      ModuleContextSentry moduleContextSentry(&mcc, parentContext);
      try {
        convertException::wrap([&]() {
          auto sentry = signalslot::make_sentry([activityRegistry, &globalContext, &mcc]() {
            activityRegistry->postModuleWriteProcessBlockSignal_.emit(globalContext, mcc);
          });
          activityRegistry->preModuleWriteProcessBlockSignal_.emit(globalContext, mcc);
          if (processBlockType == PrincipalCache::ProcessBlockType::Input) {
            mod.doWriteInputProcessBlock(processBlockPrincipal, &mcc);
          } else {
            mod.doWriteProcessBlock(processBlockPrincipal, &mcc);
          }
          sentry.succeeded();
        });
      } catch (cms::Exception& expt) {
        edm::exceptionContext(expt, mcc);
        ex = std::current_exception();
      }
      iTask.doneWaiting(ex);
    };
    async(module(), *iTask.group(), std::move(t));
  }

  template <typename T>
  bool OutputModuleCommunicatorT<T>::wantAllEvents() const {
    return module().wantAllEvents();
  }

  template <typename T>
  bool OutputModuleCommunicatorT<T>::limitReached() const {
    return module().limitReached();
  }

  template <typename T>
  void OutputModuleCommunicatorT<T>::configure(OutputModuleDescription const& desc) {
    module().configure(desc);
  }

  template <typename T>
  edm::SelectedProductsForBranchType const& OutputModuleCommunicatorT<T>::keptProducts() const {
    return module().keptProducts();
  }

  template <typename T>
  void OutputModuleCommunicatorT<T>::selectProducts(edm::ProductRegistry const& preg,
                                                    ProcessBlockHelperBase const& processBlockHelper) {
    module().selectProducts(preg, processBlockHelper);
  }

  template <typename T>
  void OutputModuleCommunicatorT<T>::setEventSelectionInfo(
      std::map<std::string, std::vector<std::pair<std::string, int>>> const& outputModulePathPositions,
      bool anyProductProduced) {
    module().setEventSelectionInfo(outputModulePathPositions, anyProductProduced);
  }

  template <typename T>
  ModuleDescription const& OutputModuleCommunicatorT<T>::description() const {
    return module().description();
  }

  namespace impl {
    std::unique_ptr<edm::OutputModuleCommunicator> createCommunicatorIfNeeded(void*) {
      return std::unique_ptr<edm::OutputModuleCommunicator>{};
    }
    std::unique_ptr<edm::OutputModuleCommunicator> createCommunicatorIfNeeded(::edm::global::OutputModuleBase* iMod) {
      return std::make_unique<OutputModuleCommunicatorT<edm::global::OutputModuleBase>>(iMod);
    }
    std::unique_ptr<edm::OutputModuleCommunicator> createCommunicatorIfNeeded(::edm::one::OutputModuleBase* iMod) {
      return std::make_unique<OutputModuleCommunicatorT<edm::one::OutputModuleBase>>(iMod);
    }
    std::unique_ptr<edm::OutputModuleCommunicator> createCommunicatorIfNeeded(::edm::limited::OutputModuleBase* iMod) {
      return std::make_unique<OutputModuleCommunicatorT<edm::limited::OutputModuleBase>>(iMod);
    }
  }  // namespace impl
}  // namespace edm

namespace edm {
  template class OutputModuleCommunicatorT<one::OutputModuleBase>;
  template class OutputModuleCommunicatorT<global::OutputModuleBase>;
  template class OutputModuleCommunicatorT<limited::OutputModuleBase>;
}  // namespace edm
