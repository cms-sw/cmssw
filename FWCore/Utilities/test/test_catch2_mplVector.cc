#include "catch2/catch_all.hpp"

#include "FWCore/Utilities/interface/mplVector.h"

#include <type_traits>
#include <vector>

TEST_CASE("edm::mpl::Vector", "[mplVector]") {
  using edm::mpl::Pop;
  using edm::mpl::Push;
  using edm::mpl::Vector;

  SECTION("contains checks membership with exact type matching") {
    STATIC_REQUIRE_FALSE(Vector<>::contains<int>());
    STATIC_REQUIRE_FALSE(Vector<>::contains<void>());
    STATIC_REQUIRE(Vector<int>::contains<int>());
    STATIC_REQUIRE_FALSE(Vector<int>::contains<double>());
    STATIC_REQUIRE(Vector<int, double, char>::contains<int>());
    STATIC_REQUIRE(Vector<int, double, char>::contains<double>());
    STATIC_REQUIRE(Vector<int, double, char>::contains<char>());
    STATIC_REQUIRE_FALSE(Vector<int, double, char>::contains<float>());
    STATIC_REQUIRE_FALSE(Vector<int>::contains<const int>());
    STATIC_REQUIRE_FALSE(Vector<int>::contains<int&>());
    STATIC_REQUIRE(Vector<const int, int&>::contains<const int>());
    STATIC_REQUIRE(Vector<const int, int&>::contains<int&>());
    STATIC_REQUIRE_FALSE(Vector<const int, int&>::contains<int>());
    STATIC_REQUIRE(Vector<int, double, int>::contains<int>());
    STATIC_REQUIRE_FALSE(Vector<int, double, int>::contains<char>());
  }

  SECTION("Pop of an empty vector has no item or remaining types") {
    using Popped = Pop<Vector<>>;
    STATIC_REQUIRE(Popped::empty);
    STATIC_REQUIRE(std::is_same_v<Popped::Item, void>);
    STATIC_REQUIRE(std::is_same_v<Popped::Remaining, Vector<>>);
  }

  SECTION("Pop of a single-element vector leaves an empty vector") {
    using Popped = Pop<Vector<int>>;
    STATIC_REQUIRE_FALSE(Popped::empty);
    STATIC_REQUIRE(std::is_same_v<Popped::Item, int>);
    STATIC_REQUIRE(std::is_same_v<Popped::Remaining, Vector<>>);
    STATIC_REQUIRE(Pop<Popped::Remaining>::empty);
  }

  SECTION("Pop preserves the order and duplicates of remaining types") {
    using First = Pop<Vector<int, double, int>>;
    using Second = Pop<First::Remaining>;
    using Third = Pop<Second::Remaining>;
    STATIC_REQUIRE_FALSE(First::empty);
    STATIC_REQUIRE(std::is_same_v<First::Item, int>);
    STATIC_REQUIRE(std::is_same_v<First::Remaining, Vector<double, int>>);
    STATIC_REQUIRE_FALSE(Second::empty);
    STATIC_REQUIRE(std::is_same_v<Second::Item, double>);
    STATIC_REQUIRE(std::is_same_v<Second::Remaining, Vector<int>>);
    STATIC_REQUIRE_FALSE(Third::empty);
    STATIC_REQUIRE(std::is_same_v<Third::Item, int>);
    STATIC_REQUIRE(std::is_same_v<Third::Remaining, Vector<>>);
    STATIC_REQUIRE(Pop<Third::Remaining>::empty);
  }

  SECTION("Push prepends a type to an empty vector") {
    using Pushed = Push<int, Vector<>>;
    STATIC_REQUIRE_FALSE(Pushed::empty);
    STATIC_REQUIRE(std::is_same_v<Pushed::Result, Vector<int>>);
  }

  SECTION("Push preserves existing order and allows duplicates") {
    using Original = Vector<double, int>;
    using Pushed = Push<int, Original>;
    using Popped = Pop<Pushed::Result>;
    STATIC_REQUIRE_FALSE(Pushed::empty);
    STATIC_REQUIRE(std::is_same_v<Pushed::Result, Vector<int, double, int>>);
    STATIC_REQUIRE(std::is_same_v<Popped::Item, int>);
    STATIC_REQUIRE(std::is_same_v<Popped::Remaining, Original>);
  }

  SECTION("forEach does not call the lambda for an empty vector") {
    int calls = 0;
    edm::mpl::forEach(Vector<>{}, [&calls]<typename T>() { ++calls; });
    REQUIRE(calls == 0);
  }

  SECTION("forEach calls the lambda once for a single type") {
    int calls = 0;
    auto lambda = [&calls]<typename T>() {
      STATIC_REQUIRE(std::is_same_v<T, int>);
      ++calls;
    };
    edm::mpl::forEach(Vector<int>{}, lambda);
    REQUIRE(calls == 1);
  }

  SECTION("forEach visits types in order including duplicates without constructing them") {
    std::vector<int> visited;
    edm::mpl::forEach(Vector<int, void, const int, int&, int>{}, [&visited]<typename T>() {
      if constexpr (std::is_same_v<T, int>) {
        visited.push_back(1);
      } else if constexpr (std::is_same_v<T, void>) {
        visited.push_back(2);
      } else if constexpr (std::is_same_v<T, const int>) {
        visited.push_back(3);
      } else if constexpr (std::is_same_v<T, int&>) {
        visited.push_back(4);
      }
    });
    REQUIRE(visited == std::vector<int>{1, 2, 3, 4, 1});
  }

  SECTION("forEach can be used in a constant expression") {
    constexpr int result = [] {
      int visited = 0;
      edm::mpl::forEach(Vector<int, double, int>{},
                        [&visited]<typename T>() { visited = 10 * visited + (std::is_same_v<T, int> ? 1 : 2); });
      return visited;
    }();
    STATIC_REQUIRE(result == 121);
  }
}
