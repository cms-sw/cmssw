/*
 *  full_chain_test.cc
 *  EDMProto
 *
 *  Created by Chris Jones on 4/3/05.
 *  Changed by Viji Sundararajan on 29-Jun-05.
 *
 */

#include "DataFormats/Provenance/interface/Timestamp.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/EventSetupProvider.h"
#include "FWCore/Framework/interface/IOVSyncValue.h"
#include "FWCore/Framework/interface/EDConsumerBase.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/ESRecordsToProductResolverIndices.h"
#include "FWCore/Framework/interface/ValidityInterval.h"

#include "FWCore/Framework/test/DummyData.h"
#include "FWCore/Framework/test/DummyFinder.h"
#include "FWCore/Framework/test/DummyESProductResolverProvider.h"
#include "FWCore/Framework/test/DummyRecord.h"
#include "FWCore/Framework/src/SynchronousEventSetupsController.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/Concurrency/interface/ThreadsController.h"
#include "FWCore/Concurrency/interface/FinalWaitingTask.h"

#include "catch2/catch_all.hpp"

#include <memory>
#include <string>
#include <vector>

using namespace edm;
using namespace edm::eventsetup;
using namespace edm::eventsetup::test;

namespace {
  ActivityRegistry activityRegistry;

  ParameterSet createDummyPset() {
    ParameterSet pset;
    std::vector<std::string> emptyVStrings;
    pset.addParameter<std::vector<std::string>>("@all_esprefers", emptyVStrings);
    pset.addParameter<std::vector<std::string>>("@all_essources", emptyVStrings);
    pset.addParameter<std::vector<std::string>>("@all_esmodules", emptyVStrings);
    return pset;
  }

  struct DummyDataConsumer : public EDConsumerBase {
    explicit DummyDataConsumer() : m_token{esConsumes()} {}

    void prefetch(edm::EventSetupImpl const& iImpl) const {
      auto const& recs = this->esGetTokenRecordIndicesVector(edm::TransitionAction::Event);
      auto const& resolvers = this->esGetTokenIndicesVector(edm::TransitionAction::Event);
      for (size_t i = 0; i != resolvers.size(); ++i) {
        auto rec = iImpl.findImpl(recs[i]);
        if (rec) {
          oneapi::tbb::task_group group;
          edm::FinalWaitingTask waitTask{group};
          rec->prefetchAsync(
              WaitingTaskHolder(group, &waitTask), resolvers[i], &iImpl, edm::ServiceToken{}, edm::ESParentContext{});
          waitTask.wait();
        }
      }
    }

    ESGetToken<edm::eventsetup::test::DummyData, edm::DefaultRecord> m_token;
  };
}  // namespace

TEST_CASE("FullChain", "[Framework][EventSetup]") {
  auto m_scheduler = std::make_unique<edm::ThreadsController>(1);

  SECTION("getfromproductresolverproviderTest") {
    SynchronousEventSetupsController controller;
    ParameterSet pset = createDummyPset();
    EventSetupProvider& provider = *controller.makeProvider(pset, &activityRegistry);

    auto dummyFinder = std::make_shared<DummyFinder>();
    dummyFinder->setInterval(ValidityInterval(IOVSyncValue(Timestamp(1)), IOVSyncValue(Timestamp(5))));
    controller.addExtra(dummyFinder);

    auto resolverProvider = std::make_shared<DummyESProductResolverProvider>();
    controller.addExtra(resolverProvider);

    edm::ESParentContext pc;
    for (unsigned int iTime = 1; iTime != 6; ++iTime) {
      const Timestamp time(iTime);
      controller.eventSetupForInstance(IOVSyncValue(time));
      DummyDataConsumer consumer;
      consumer.updateLookup(provider.recordsToResolverIndices());
      consumer.prefetch(provider.eventSetupImpl());
      EventSetup eventSetup(provider.eventSetupImpl(),
                            static_cast<unsigned int>(edm::TransitionAction::Event),
                            consumer.esGetTokenIndices(edm::TransitionAction::Event),
                            pc);
      ESHandle<DummyData> pDummy = eventSetup.getHandle(consumer.m_token);
      REQUIRE(0 != pDummy.product());

      pDummy = eventSetup.getHandle(consumer.m_token);
      REQUIRE(0 != pDummy.product());
    }
  }
}
