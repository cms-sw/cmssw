// -*- C++ -*-

#include "GeneratorInterface/Core/interface/HadronizerFilter.h"
#include "GeneratorInterface/ExternalDecays/interface/ExternalDecayDriver.h"
#include "FWCore/ServiceRegistry/interface/ServiceRegistry.h"
#include "FWCore/Utilities/interface/ThreadHandoff.h"
#include "FWCore/Framework/interface/ModuleContextSentry.h"
#include "FWCore/ServiceRegistry/interface/CurrentModuleOnThread.h"
#include <stdexcept>

#include "Pythia6Hadronizer.h"

namespace gen {

  class Pythia6HadronizerFilter final
      : public edm::HadronizerFilter<Pythia6Hadronizer, ExternalDecayDriver> {
  public:
    using Base = edm::HadronizerFilter<Pythia6Hadronizer, ExternalDecayDriver>;

    explicit Pythia6HadronizerFilter(edm::ParameterSet const& ps)
        : Base(ps), threadHandoff_(16 * 1024 * 1024) {}

    void beginRun(
        edm::Run const& run,
        edm::EventSetup const& es) override {
      runOnGeneratorThread([&] { Base::beginRun(run, es); });
    }

    void beginLuminosityBlockProduce(
        edm::LuminosityBlock& lumi,
        edm::EventSetup const& es) override {
      runOnGeneratorThread(
          [&] { Base::beginLuminosityBlockProduce(lumi, es); });
    }

    bool filter(edm::Event& ev, edm::EventSetup const& es) override {
      bool accepted = false;
      runOnGeneratorThread(
          [&] { accepted = Base::filter(ev, es); });
      return accepted;
    }

    void endLuminosityBlock(
        edm::LuminosityBlock const& lumi,
        edm::EventSetup const& es) override {
      runOnGeneratorThread(
          [&] { Base::endLuminosityBlock(lumi, es); });
    }

    void endLuminosityBlockProduce(
        edm::LuminosityBlock& lumi,
        edm::EventSetup const& es) override {
      runOnGeneratorThread(
          [&] { Base::endLuminosityBlockProduce(lumi, es); });
    }

    void endRunProduce(
        edm::Run& run,
        edm::EventSetup const& es) override {
      runOnGeneratorThread(
          [&] { Base::endRunProduce(run, es); });
    }

  private:
    template <typename F>
    void runOnGeneratorThread(F&& fn) {
      auto token = edm::ServiceRegistry::instance().presentToken();

      auto const* context =
          edm::CurrentModuleOnThread::getCurrentModuleOnThread();

      if (context == nullptr) {
        throw std::runtime_error(
            "Pythia6 ThreadHandoff: missing ModuleCallingContext");
      }

      auto const* description = context->moduleDescription();
      auto parentContext = context->parent();

      threadHandoff_.runAndWait([&] {
        edm::ServiceRegistry::Operate operate(token);

        edm::ModuleCallingContext localContext(description);
        edm::ModuleContextSentry sentry(&localContext, parentContext);

        fn();
      });
    }

    // Keep Pythia6 initialization and event processing on the same
    // thread because LHAPDF 6.5.x uses thread-local PDF state.
    edm::ThreadHandoff threadHandoff_;
  };

}  // namespace gen

using gen::Pythia6HadronizerFilter;
DEFINE_FWK_MODULE(Pythia6HadronizerFilter);
