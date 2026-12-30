#include <functional>
#include <limits>
#include <type_traits>
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/TransitionAction.h"
#include "catch2/catch_all.hpp"

namespace edm {
  class Event;
  class Run;

  class TestEDGetToken {
  public:
    template <typename... Args>
    static edm::EDGetToken makeToken(Args&&... iArgs) {
      return edm::EDGetToken(std::forward<Args>(iArgs)...);
    }

    template <typename T, typename TR = edm::gettoken::DefaultTransition, typename... Args>
    static edm::EDGetTokenT<T, TR> makeTokenT(Args&&... iArgs) {
      return edm::EDGetTokenT<T, TR>(std::forward<Args>(iArgs)...);
    }

    template <typename T, typename... Args>
    static const edm::EDGetTokenT<T> makeConstTokenT(Args&&... iArgs) {
      return edm::EDGetTokenT<T>(std::forward<Args>(iArgs)...);
    }
  };
}  // namespace edm

namespace {
  class Adapter {
  public:
    template <typename T, typename U>
    edm::EDGetTokenT<T> consumes() const {
      return edm::TestEDGetToken::makeTokenT<T>(11U);
    }
  };

  template <edm::TransitionAction TA>
  class RunAdapter {
  public:
    template <typename T, typename TR>
    edm::EDGetTokenT<T, TR> consumes() const {
      static_assert(std::is_same_v<T, int>);
      static_assert(std::is_same_v<TR, edm::Run>);
      static_assert(TA == edm::TransitionAction::BeginRun);
      return edm::TestEDGetToken::makeTokenT<T, TR>(12U, static_cast<unsigned int>(TA));
    }
  };

  template <edm::TransitionAction TA>
  RunAdapter<TA> consumes() {
    return {};
  }

  using DefaultEventToken = edm::EDGetTokenT<int>;
  using ExplicitEventToken = edm::EDGetTokenT<int, edm::Event>;
  using RunToken = edm::EDGetTokenT<int, edm::Run>;
  static_assert(!std::is_same_v<DefaultEventToken, ExplicitEventToken>);
  static_assert(!std::is_constructible_v<DefaultEventToken, ExplicitEventToken>);
  static_assert(!std::is_assignable_v<ExplicitEventToken&, DefaultEventToken>);
  static_assert(!std::is_constructible_v<RunToken, DefaultEventToken>);
  static_assert(std::is_convertible_v<DefaultEventToken, edm::EDGetToken>);
  static_assert(std::is_convertible_v<ExplicitEventToken, edm::EDGetToken>);
  static_assert(std::is_convertible_v<RunToken, edm::EDGetToken>);
  static_assert(std::is_constructible_v<RunToken, RunAdapter<edm::TransitionAction::BeginRun>>);
  static_assert(std::is_assignable_v<RunToken&, RunAdapter<edm::TransitionAction::BeginRun>>);
  static_assert(!std::is_constructible_v<RunToken, int>);
}  // namespace

TEST_CASE("Test EDGetToken", "[EDGetToken]") {
  SECTION("EDGetTokenT") {
    SECTION("No argument ctr") {
      edm::EDGetTokenT<int> token1 = edm::TestEDGetToken::makeTokenT<int>();
      REQUIRE(token1.isUninitialized());
      REQUIRE((token1.index() == 0xFFFFFFFF));
      REQUIRE(token1.callID() == std::numeric_limits<unsigned int>::max());
      edm::EDGetToken erased = token1;
      REQUIRE(erased.isUninitialized());
      REQUIRE(erased.callID() == token1.callID());
    }
    SECTION("1 arg ctr") {
      edm::EDGetTokenT<int> token2 = edm::TestEDGetToken::makeTokenT<int>(11U);
      REQUIRE(!token2.isUninitialized());
      REQUIRE((token2.index() == 11));
    }
    SECTION("non const arg copy ctr") {
      edm::EDGetTokenT<int> token2 = edm::TestEDGetToken::makeTokenT<int>(11U);
      edm::EDGetTokenT<int> token3(token2);
      REQUIRE(!token3.isUninitialized());
      REQUIRE((token3.index() == 11));
    }

    SECTION("const arg copy ctr") {
      const edm::EDGetTokenT<int> cToken2 = edm::TestEDGetToken::makeTokenT<int>(11U);
      edm::EDGetTokenT<int> token4(cToken2);
      REQUIRE(!token4.isUninitialized());
      REQUIRE(token4.index() == 11);
    }

    SECTION("const arg copy ctr with move") {
      auto const t = edm::TestEDGetToken::makeConstTokenT<int>(11U);
      const edm::EDGetTokenT<int> cToken2{std::move(t)};
      REQUIRE(!cToken2.isUninitialized());
      REQUIRE(cToken2.index() == 11);
    }

    SECTION("Use Adapter") {
      Adapter a;
      const edm::EDGetTokenT<int> cToken2{a};
      REQUIRE(!cToken2.isUninitialized());
      REQUIRE(cToken2.index() == 11);
    }

    SECTION("Use Adapter with Run transition") {
      const edm::EDGetTokenT<int, edm::Run> token{consumes<edm::TransitionAction::BeginRun>()};
      REQUIRE(!token.isUninitialized());
      REQUIRE(token.index() == 12);
      REQUIRE(token.callID() == static_cast<unsigned int>(edm::TransitionAction::BeginRun));

      edm::EDGetTokenT<int, edm::Run> assigned;
      REQUIRE(assigned.isUninitialized());
      assigned = consumes<edm::TransitionAction::BeginRun>();
      REQUIRE(assigned.index() == 12);
      REQUIRE(assigned.callID() == token.callID());
      edm::EDGetToken erased = assigned;
      REQUIRE(erased.index() == assigned.index());
      REQUIRE(erased.callID() == assigned.callID());
      edm::EDGetToken copy = erased;
      REQUIRE(copy.callID() == erased.callID());
      edm::EDGetTokenT<int, edm::Run> moved = std::move(assigned);
      REQUIRE(moved.callID() == token.callID());
    }
  }

  SECTION("EDGetToken") {
    SECTION("No arg ctr") {
      edm::EDGetToken token10 = edm::TestEDGetToken::makeToken();
      REQUIRE(token10.isUninitialized());
      REQUIRE(token10.index() == 0xFFFFFFFF);
      REQUIRE(token10.callID() == std::numeric_limits<unsigned int>::max());
    }

    SECTION("1 arg ctr") {
      edm::EDGetToken token11 = edm::TestEDGetToken::makeToken(100);
      REQUIRE(!token11.isUninitialized());
      REQUIRE(token11.index() == 100);
    }

    SECTION("EDGetTokenT to EDGetToken ctr") {
      edm::EDGetTokenT<int> token2 = edm::TestEDGetToken::makeTokenT<int>(11U);
      edm::EDGetToken token12(token2);
      REQUIRE(!token12.isUninitialized());
      REQUIRE(token12.index() == 11);
    }
  }
}
