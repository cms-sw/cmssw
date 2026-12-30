// -*- C++ -*-
//
// Package:     Package
// Class  :     edconsumerbase_t
//
// Implementation:
//     [Notes on implementation]
//
// Original Author:  Chris Jones
//         Created:  Sat, 06 Apr 2013 16:39:12 GMT
//

// system include files
#include <vector>
#include <iostream>

// user include files
#include "catch2/catch_all.hpp"
#include "FWCore/Framework/interface/EDConsumerBase.h"
#include "FWCore/Framework/interface/ConsumesCollector.h"
#include "FWCore/Framework/interface/InputProcessBlock.h"
#include "FWCore/Framework/interface/ProductResolverIndexAndSkipBit.h"
#include "FWCore/Framework/interface/TransitionsFwd.h"

#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/TypeToGet.h"

#include "DataFormats/Provenance/interface/ProductResolverIndexHelper.h"
#include "DataFormats/TestObjects/interface/ToyProducts.h"

#include "DataFormats/Provenance/interface/EventID.h"
#include "DataFormats/Provenance/interface/ProductID.h"

#include "DataFormats/Common/interface/View.h"

static_assert(edm::BranchTypeForTransition_v<edm::Event> == edm::InEvent);
static_assert(edm::BranchTypeForTransition_v<edm::LuminosityBlock> == edm::InLumi);
static_assert(edm::BranchTypeForTransition_v<edm::Run> == edm::InRun);
static_assert(edm::BranchTypeForTransition_v<edm::InputProcessBlock> == edm::InProcess);

namespace {
  class TestConsumer : public edm::EDConsumerBase {
  public:
    using edm::EDConsumerBase::consumes;
    using edm::EDConsumerBase::consumesCollector;
  };

  struct InvalidTransition {};

  template <typename Consumer, typename Transition>
  concept CanConsumeTyped = requires(Consumer& consumer, edm::InputTag const& tag) {
    consumer.template consumes<int, Transition, edm::TransitionAction::EndRun>(tag);
  };

  template <typename Consumer, typename Transition>
  concept CanConsumeUntyped = requires(Consumer& consumer, edm::TypeToGet const& type, edm::InputTag const& tag) {
    consumer.template consumes<Transition, edm::TransitionAction::EndRun>(type, tag);
  };

  class IntsConsumer : public edm::EDConsumerBase {
  public:
    IntsConsumer(std::vector<edm::InputTag> const& iTags) {
      m_tokens.reserve(iTags.size());
      for (auto const& tag : iTags) {
        m_tokens.emplace_back(consumes(tag));
      }
    }

    std::vector<edm::EDGetTokenT<std::vector<int>>> m_tokens;
  };

  class TypeToGetConsumer : public edm::EDConsumerBase {
  public:
    TypeToGetConsumer(std::vector<std::pair<edm::TypeToGet, edm::InputTag>> const& iTags) {
      m_tokens.reserve(iTags.size());
      for (auto const& typeTag : iTags) {
        m_tokens.push_back(consumes(typeTag.first, typeTag.second));
      }
    }

    std::vector<edm::EDGetToken> m_tokens;
  };

  class IntsConsumesCollectorConsumer : public edm::EDConsumerBase {
  public:
    IntsConsumesCollectorConsumer(std::vector<edm::InputTag> const& iTags) {
      m_tokens.reserve(iTags.size());
      edm::ConsumesCollector collector{consumesCollector()};
      edm::ConsumesCollector collectorCopy(collector);
      edm::ConsumesCollector collectorCopy1(collector);
      edm::ConsumesCollector collectorCopy2(collector);
      collectorCopy1 = collectorCopy;
      collectorCopy2 = std::move(collectorCopy1);

      for (auto const& tag : iTags) {
        m_tokens.emplace_back(collectorCopy2.consumes(tag));
      }
    }

    std::vector<edm::EDGetTokenT<std::vector<int>>> m_tokens;
  };

  class TransitionConsumer : public edm::EDConsumerBase {
  public:
    TransitionConsumer()
        : runToken(consumes<int, edm::Run, edm::TransitionAction::Event>(edm::InputTag("runProduct"))),
          lumiToken(consumesCollector().consumes<edm::TransitionAction::Event>(edm::InputTag("lumiProduct"))) {}

    edm::EDGetTokenT<int, edm::Run> runToken;
    edm::EDGetTokenT<int, edm::LuminosityBlock> lumiToken;
  };
}  // namespace

TEST_CASE("EDConsumerBase", "[Framework]") {
  constexpr const auto skipCurrentProcessLabel = edm::ProductResolverIndexHelper::skipCurrentProcessLabel();

  SECTION("transition branch types") {
    STATIC_REQUIRE((CanConsumeTyped<TestConsumer, edm::Run>));
    STATIC_REQUIRE((CanConsumeUntyped<TestConsumer, edm::Run>));
    STATIC_REQUIRE((CanConsumeTyped<TestConsumer, edm::LuminosityBlock>));
    STATIC_REQUIRE((CanConsumeUntyped<TestConsumer, edm::LuminosityBlock>));
    STATIC_REQUIRE((CanConsumeTyped<TestConsumer, edm::InputProcessBlock>));
    STATIC_REQUIRE((CanConsumeUntyped<TestConsumer, edm::InputProcessBlock>));
    STATIC_REQUIRE((!CanConsumeTyped<TestConsumer, InvalidTransition>));
    STATIC_REQUIRE((!CanConsumeUntyped<TestConsumer, InvalidTransition>));
    STATIC_REQUIRE((CanConsumeTyped<edm::ConsumesCollector, edm::Run>));
    STATIC_REQUIRE((CanConsumeUntyped<edm::ConsumesCollector, edm::LuminosityBlock>));
    STATIC_REQUIRE((!CanConsumeTyped<edm::ConsumesCollector, InvalidTransition>));
    STATIC_REQUIRE((!CanConsumeUntyped<edm::ConsumesCollector, InvalidTransition>));
  }

  SECTION("consumes call IDs") {
    TestConsumer consumer;
    auto event = consumer.consumes<int>(edm::InputTag("event"));
    auto runDuringEvent = consumer.consumes<int, edm::Run, edm::TransitionAction::Event>(edm::InputTag("run"));
    auto beginRun = consumer.consumes<int, edm::Run, edm::TransitionAction::BeginRun>(edm::InputTag("begin"));
    auto endRun =
        consumer.consumes<edm::Run, edm::TransitionAction::EndRun>(edm::TypeToGet::make<int>(), edm::InputTag("end"));
    auto collector = consumer.consumesCollector();
    edm::EDGetTokenT<int, edm::LuminosityBlock> endLumi{
        collector.consumes<edm::TransitionAction::EndLuminosityBlock>(edm::InputTag("lumi"))};
    auto input = collector.consumes<int, edm::InputProcessBlock, edm::TransitionAction::AccessInputProcessBlock>(
        edm::InputTag("input"));
    auto untypedEvent = collector.consumes(edm::TypeToGet::make<int>(), edm::InputTag("untyped"));
    auto untypedBegin = collector.consumes<edm::Run, edm::TransitionAction::BeginRun>(edm::TypeToGet::make<int>(),
                                                                                      edm::InputTag("collector"));

    REQUIRE(event.callID() == static_cast<unsigned int>(edm::TransitionAction::Event));
    REQUIRE(runDuringEvent.callID() == static_cast<unsigned int>(edm::TransitionAction::Event));
    REQUIRE(beginRun.callID() == static_cast<unsigned int>(edm::TransitionAction::BeginRun));
    REQUIRE(endRun.callID() == static_cast<unsigned int>(edm::TransitionAction::EndRun));
    REQUIRE(endLumi.callID() == static_cast<unsigned int>(edm::TransitionAction::EndLuminosityBlock));
    REQUIRE(input.callID() == static_cast<unsigned int>(edm::TransitionAction::AccessInputProcessBlock));
    REQUIRE(untypedEvent.callID() == static_cast<unsigned int>(edm::TransitionAction::Event));
    REQUIRE(untypedBegin.callID() == static_cast<unsigned int>(edm::TransitionAction::BeginRun));

    edm::EDGetToken erased = beginRun;
    REQUIRE(erased.callID() == beginRun.callID());
    edm::InputTag tag("begin");
    auto registered = consumer.getRegisteredToken(edm::TypeID(typeid(int)), "begin", "", "", edm::InRun, false);
    REQUIRE(registered.index() == beginRun.index());
    REQUIRE(registered.callID() == beginRun.callID());
    tag.cacheToken(registered);
    REQUIRE(tag.cachedToken().callID() == beginRun.callID());
    auto missing = consumer.getRegisteredToken(edm::TypeID(typeid(int)), "missing", "", "", edm::InRun, false);
    REQUIRE(missing.isUninitialized());
    REQUIRE(missing.callID() == edm::EDGetToken{}.callID());
  }

  SECTION("testRegularType") {
    edm::ProductResolverIndexHelper helper;

    edm::TypeID typeIDProductID(typeid(edm::ProductID));
    edm::TypeID typeIDEventID(typeid(edm::EventID));
    edm::TypeID typeIDVectorInt(typeid(std::vector<int>));
    edm::TypeID typeIDSetInt(typeid(std::set<int>));
    edm::TypeID typeIDVSimpleDerived(typeid(std::vector<edmtest::SimpleDerived>));

    //ProductResolverIndex
    helper.insert(typeIDVectorInt, "labelC", "instanceC", "processC");       // 0
    helper.insert(typeIDVectorInt, "label", "instance", "process");          // 1
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB");         // 2
    helper.insert(typeIDEventID, "label", "instanceB", "processB");          // 3
    helper.insert(typeIDEventID, "labelX", "instanceB", "processB");         // 4
    helper.insert(typeIDEventID, "labelB", "instance", "processB");          // 5
    helper.insert(typeIDEventID, "labelB", "instanceX", "processB");         // 6
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB1");        // 7
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB3");        // 8
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB2");        // 9
    helper.insert(typeIDProductID, "label", "instance", "process");          // 10
    helper.insert(typeIDEventID, "label", "instance", "process");            // 11
    helper.insert(typeIDProductID, "labelA", "instanceA", "processA");       // 12
    helper.insert(typeIDSetInt, "labelC", "instanceC", "processC");          // 13
    helper.insert(typeIDVSimpleDerived, "labelC", "instanceC", "processC");  // 14

    {
      std::vector<std::string> processNames = {
          "processC", "process", "processB", "processB1", "processB2", "processB3", "processA"};
      helper.setFrozen(processNames);
    }

    edm::TypeID typeID_vint(typeid(std::vector<int>));
    const auto vint_c = helper.index(edm::PRODUCT_TYPE, typeID_vint, "labelC", "instanceC", "processC");
    const auto vint_c_skipCurrent =
        helper.index(edm::PRODUCT_TYPE, typeID_vint, "labelC", "instanceC", skipCurrentProcessLabel);
    REQUIRE(edm::ProductResolverIndexInvalid == vint_c_skipCurrent);
    const auto vint_c_no_proc = helper.index(edm::PRODUCT_TYPE, typeID_vint, "labelC", "instanceC", 0);
    REQUIRE(vint_c == vint_c_no_proc);
    const auto vint_blank = helper.index(edm::PRODUCT_TYPE, typeID_vint, "label", "instance", "process");
    const auto vint_blank_no_proc = helper.index(edm::PRODUCT_TYPE, typeID_vint, "label", "instance", 0);
    {
      std::vector<edm::InputTag> vTags = {{"label", "instance", "process"}, {"labelC", "instanceC", "processC"}};
      IntsConsumer intConsumer{vTags};
      intConsumer.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumer.m_tokens[0].index() == 0);
      REQUIRE(intConsumer.m_tokens[1].index() == 1);

      REQUIRE(vint_c ==
              intConsumer.indexFrom(intConsumer.m_tokens[1], edm::InEvent, typeID_vint).productResolverIndex());
      REQUIRE(vint_blank ==
              intConsumer.indexFrom(intConsumer.m_tokens[0], edm::InEvent, typeID_vint).productResolverIndex());

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumer.itemsToGetFrom(edm::TransitionAction::Event);

      REQUIRE(2 == indices.size());
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_c, false)));
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_blank, false)));
    }
    {
      std::vector<edm::InputTag> vTags = {{"label", "instance", "process"}, {"labelC", "instanceC", "processC"}};
      IntsConsumesCollectorConsumer intConsumer{vTags};
      intConsumer.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumer.m_tokens[0].index() == 0);
      REQUIRE(intConsumer.m_tokens[1].index() == 1);

      REQUIRE(vint_c ==
              intConsumer.indexFrom(intConsumer.m_tokens[1], edm::InEvent, typeID_vint).productResolverIndex());
      REQUIRE(vint_blank ==
              intConsumer.indexFrom(intConsumer.m_tokens[0], edm::InEvent, typeID_vint).productResolverIndex());

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumer.itemsToGetFrom(edm::TransitionAction::Event);

      REQUIRE(2 == indices.size());
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_c, false)));
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_blank, false)));
    }
    {
      std::vector<edm::InputTag> vTagsRev = {{"labelC", "instanceC", "processC"}, {"label", "instance", "process"}};
      IntsConsumer intConsumerRev{vTagsRev};
      intConsumerRev.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumerRev.m_tokens[0].index() == 0);
      REQUIRE(intConsumerRev.m_tokens[1].index() == 1);

      REQUIRE(vint_c ==
              intConsumerRev.indexFrom(intConsumerRev.m_tokens[0], edm::InEvent, typeID_vint).productResolverIndex());
      REQUIRE(vint_blank ==
              intConsumerRev.indexFrom(intConsumerRev.m_tokens[1], edm::InEvent, typeID_vint).productResolverIndex());

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumerRev.itemsToGetFrom(edm::TransitionAction::Event);

      REQUIRE(2 == indices.size());
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_c, false)));
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_blank, false)));
    }
    {
      std::vector<edm::InputTag> vTagsRev = {{"labelC", "instanceC", "processC"}, {"label", "instance", "process"}};
      IntsConsumesCollectorConsumer intConsumerRev{vTagsRev};
      intConsumerRev.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumerRev.m_tokens[0].index() == 0);
      REQUIRE(intConsumerRev.m_tokens[1].index() == 1);

      REQUIRE(edm::ProductResolverIndexAndSkipBit(vint_c, false) ==
              intConsumerRev.indexFrom(intConsumerRev.m_tokens[0], edm::InEvent, typeID_vint));
      REQUIRE(edm::ProductResolverIndexAndSkipBit(vint_blank, false) ==
              intConsumerRev.indexFrom(intConsumerRev.m_tokens[1], edm::InEvent, typeID_vint));

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumerRev.itemsToGetFrom(edm::TransitionAction::Event);

      REQUIRE(2 == indices.size());
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_c, false)));
      REQUIRE(indices.end() !=
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_blank, false)));
    }
    {
      //test default process
      std::vector<edm::InputTag> vTags = {{"label", "instance"}, {"labelC", "instanceC", "@skipCurrentProcess"}};
      IntsConsumer intConsumer{vTags};
      intConsumer.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumer.m_tokens[0].index() == 0);
      REQUIRE(intConsumer.m_tokens[1].index() == 1);

      REQUIRE(edm::ProductResolverIndexAndSkipBit(vint_c_skipCurrent, true) ==
              intConsumer.indexFrom(intConsumer.m_tokens[1], edm::InEvent, typeID_vint));
      REQUIRE(edm::ProductResolverIndexAndSkipBit(vint_blank_no_proc, false) ==
              intConsumer.indexFrom(intConsumer.m_tokens[0], edm::InEvent, typeID_vint));

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumer.itemsToGetFrom(edm::TransitionAction::Event);

      REQUIRE(1 == indices.size());
      REQUIRE(indices.end() ==
              std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(vint_c_skipCurrent, true)));
      REQUIRE(indices.end() != std::find(indices.begin(),
                                         indices.end(),
                                         edm::ProductResolverIndexAndSkipBit(vint_blank_no_proc, false)));
    }
    {
      //Ask for something that doesn't exist
      std::vector<edm::InputTag> vTags = {{"notHere"}};
      IntsConsumer intConsumer{vTags};
      intConsumer.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumer.m_tokens[0].index() == 0);
      REQUIRE(edm::ProductResolverIndexInvalid ==
              intConsumer.indexFrom(intConsumer.m_tokens[0], edm::InEvent, typeID_vint).productResolverIndex());

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumer.itemsToGetFrom(edm::TransitionAction::Event);
      //nothing to get since not here
      REQUIRE(0 == indices.size());
    }

    {
      //Use an empty tag
      std::vector<edm::InputTag> vTags = {{}};
      IntsConsumer intConsumer{vTags};
      intConsumer.updateLookup(edm::InEvent, helper);

      REQUIRE(intConsumer.m_tokens[0].index() == 0);
      REQUIRE(edm::ProductResolverIndexInvalid ==
              intConsumer.indexFrom(intConsumer.m_tokens[0], edm::InEvent, typeID_vint).productResolverIndex());

      std::vector<edm::ProductResolverIndexAndSkipBit> indices =
          intConsumer.itemsToGetFrom(edm::TransitionAction::Event);
      //nothing to get since not here
      REQUIRE(0 == indices.size());
    }
  }

  SECTION("testViewType") {
    edm::ProductResolverIndexHelper helper;

    edm::TypeID typeIDProductID(typeid(edm::ProductID));
    edm::TypeID typeIDEventID(typeid(edm::EventID));
    edm::TypeID typeIDVectorInt(typeid(std::vector<int>));
    edm::TypeID typeIDSetInt(typeid(std::set<int>));
    edm::TypeID typeIDVSimpleDerived(typeid(std::vector<edmtest::SimpleDerived>));

    helper.insert(typeIDVectorInt, "labelC", "instanceC", "processC");       // 0
    helper.insert(typeIDVectorInt, "label", "instance", "process");          // 1
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB");         // 2
    helper.insert(typeIDEventID, "label", "instanceB", "processB");          // 3
    helper.insert(typeIDEventID, "labelX", "instanceB", "processB");         // 4
    helper.insert(typeIDEventID, "labelB", "instance", "processB");          // 5
    helper.insert(typeIDEventID, "labelB", "instanceX", "processB");         // 6
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB1");        // 7
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB3");        // 8
    helper.insert(typeIDEventID, "labelB", "instanceB", "processB2");        // 9
    helper.insert(typeIDProductID, "label", "instance", "process");          // 10
    helper.insert(typeIDEventID, "label", "instance", "process");            // 11
    helper.insert(typeIDProductID, "labelA", "instanceA", "processA");       // 12
    helper.insert(typeIDSetInt, "labelC", "instanceC", "processC");          // 13
    helper.insert(typeIDVSimpleDerived, "labelC", "instanceC", "processC");  // 14

    {
      std::vector<std::string> processNames = {
          "processC", "process", "processB", "processB1", "processB2", "processB3", "processA"};
      helper.setFrozen(processNames);
    }

    edm::TypeID typeID_int(typeid(int));
    edm::TypeID typeID_Simple(typeid(edmtest::Simple));

    const auto v_int = helper.index(edm::ELEMENT_TYPE, typeID_int, "label", "instance", "process");
    const auto v_simple = helper.index(edm::ELEMENT_TYPE, typeID_Simple, "labelC", "instanceC", "processC");

    const auto v_int_no_proc = helper.index(edm::ELEMENT_TYPE, typeID_int, "label", "instance");
    const auto v_simple_no_proc = helper.index(edm::ELEMENT_TYPE, typeID_Simple, "labelC", "instanceC");
    REQUIRE(v_simple_no_proc == v_simple);
    const auto v_simple_skip = helper.index(edm::ELEMENT_TYPE, typeID_Simple, "labelC", skipCurrentProcessLabel);

    {
      std::vector<std::pair<edm::TypeToGet, edm::InputTag>> vT = {
          {edm::TypeToGet::make<edm::View<int>>(), {"label", "instance", "process"}},
          {edm::TypeToGet::make<edm::View<edmtest::Simple>>(), {"labelC", "instanceC", "processC"}}};
      TypeToGetConsumer consumer{vT};

      consumer.updateLookup(edm::InEvent, helper);
      REQUIRE(edm::ProductResolverIndexAndSkipBit(v_int, false) ==
              consumer.indexFrom(consumer.m_tokens[0], edm::InEvent, typeID_int));
      REQUIRE(edm::ProductResolverIndexAndSkipBit(v_simple, false) ==
              consumer.indexFrom(consumer.m_tokens[1], edm::InEvent, typeID_Simple));

      {
        std::vector<edm::ProductResolverIndexAndSkipBit> indices =
            consumer.itemsToGetFrom(edm::TransitionAction::Event);

        REQUIRE(2 == indices.size());
        REQUIRE(indices.end() !=
                std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(v_int, false)));
        REQUIRE(indices.end() !=
                std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(v_simple, false)));
      }
    }

    {
      std::vector<std::pair<edm::TypeToGet, edm::InputTag>> vT = {
          {edm::TypeToGet::make<edm::View<int>>(), {"label", "instance"}},
          {edm::TypeToGet::make<edm::View<edmtest::Simple>>(), {"labelC", "instanceC", "@skipCurrentProcess"}}};
      TypeToGetConsumer consumer{vT};

      consumer.updateLookup(edm::InEvent, helper);

      REQUIRE(edm::ProductResolverIndexAndSkipBit(v_int_no_proc, false) ==
              consumer.indexFrom(consumer.m_tokens[0], edm::InEvent, typeID_int));
      REQUIRE(edm::ProductResolverIndexAndSkipBit(v_simple_skip, true) ==
              consumer.indexFrom(consumer.m_tokens[1], edm::InEvent, typeID_Simple));
      {
        std::vector<edm::ProductResolverIndexAndSkipBit> indices =
            consumer.itemsToGetFrom(edm::TransitionAction::Event);

        REQUIRE(1 == indices.size());
        REQUIRE(indices.end() !=
                std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(v_int_no_proc, false)));
        REQUIRE(indices.end() ==
                std::find(indices.begin(), indices.end(), edm::ProductResolverIndexAndSkipBit(v_simple_skip, true)));
      }
    }

    {
      //Ask for something that doesn't exist
      std::vector<std::pair<edm::TypeToGet, edm::InputTag>> vT = {
          {edm::TypeToGet::make<edm::View<int>>(), {"notHere", ""}}};
      TypeToGetConsumer consumer{vT};
      consumer.updateLookup(edm::InEvent, helper);

      REQUIRE(consumer.m_tokens[0].index() == 0);
      REQUIRE(edm::ProductResolverIndexInvalid ==
              consumer.indexFrom(consumer.m_tokens[0], edm::InEvent, typeID_int).productResolverIndex());
      {
        std::vector<edm::ProductResolverIndexAndSkipBit> indices =
            consumer.itemsToGetFrom(edm::TransitionAction::Event);

        REQUIRE(0 == indices.size());
      }
    }
  }
}

TEST_CASE("Event-action run and lumi consumes", "[Framework][EDGetToken]") {
  edm::ProductResolverIndexHelper runLookup;
  edm::ProductResolverIndexHelper lumiLookup;
  edm::TypeID type(typeid(int));
  runLookup.insert(type, "runProduct", "", "TEST");
  lumiLookup.insert(type, "lumiProduct", "", "TEST");
  runLookup.setFrozen({"TEST"});
  lumiLookup.setFrozen({"TEST"});

  TransitionConsumer consumer;
  consumer.updateLookup(edm::InRun, runLookup);
  consumer.updateLookup(edm::InLumi, lumiLookup);
  REQUIRE_FALSE(consumer.runToken.isUninitialized());
  REQUIRE_FALSE(consumer.lumiToken.isUninitialized());
  REQUIRE(consumer.indexFrom(consumer.runToken, edm::InRun, type).productResolverIndex() !=
          edm::ProductResolverIndexInvalid);
  REQUIRE(consumer.indexFrom(consumer.lumiToken, edm::InLumi, type).productResolverIndex() !=
          edm::ProductResolverIndexInvalid);
  REQUIRE(consumer.indexFrom(consumer.runToken, edm::InRun, type).productResolverIndex() ==
          runLookup.index(edm::PRODUCT_TYPE, type, "runProduct", "", nullptr));
  REQUIRE(consumer.indexFrom(consumer.lumiToken, edm::InLumi, type).productResolverIndex() ==
          lumiLookup.index(edm::PRODUCT_TYPE, type, "lumiProduct", "", nullptr));
}
