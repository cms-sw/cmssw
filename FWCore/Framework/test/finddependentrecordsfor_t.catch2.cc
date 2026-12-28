#include "catch2/catch_all.hpp"

#include "FWCore/Framework/interface/findDependentRecordsFor.h"
#include "FWCore/Framework/test/DepOn2Record.h"
#include "FWCore/Framework/test/DepOnDepRecord.h"
#include "FWCore/Framework/test/DepRecord.h"
#include "FWCore/Framework/test/Dummy2Record.h"
#include "FWCore/Framework/test/DummyRecord.h"

#include <set>

namespace {
  class EmptyDependenciesRecord
      : public edm::eventsetup::DependentRecordImplementation<EmptyDependenciesRecord, edm::mpl::Vector<>> {};

  class RepeatedDependenciesRecord : public edm::eventsetup::DependentRecordImplementation<
                                         RepeatedDependenciesRecord,
                                         edm::mpl::Vector<DummyRecord, Dummy2Record, DummyRecord, Dummy2Record>> {};
}  // namespace

TEST_CASE("findDependentRecordsFor", "[Framework][EventSetup]") {
  using edm::eventsetup::EventSetupRecordKey;
  using edm::eventsetup::findDependentRecordsFor;

  SECTION("Independent records have no dependencies") {
    REQUIRE(findDependentRecordsFor<DummyRecord>().empty());
    REQUIRE(findDependentRecordsFor<Dummy2Record>().empty());
  }

  SECTION("An empty declared dependency list has no dependencies") {
    REQUIRE(findDependentRecordsFor<EmptyDependenciesRecord>().empty());
  }

  SECTION("A single declared dependency is returned") {
    const std::set<EventSetupRecordKey> expected{EventSetupRecordKey::makeKey<DummyRecord>()};
    REQUIRE(findDependentRecordsFor<DepRecord>() == expected);
  }

  SECTION("All declared dependencies are returned") {
    const std::set<EventSetupRecordKey> expected{EventSetupRecordKey::makeKey<DummyRecord>(),
                                                 EventSetupRecordKey::makeKey<Dummy2Record>()};
    REQUIRE(findDependentRecordsFor<DepOn2Record>() == expected);
  }

  SECTION("Only direct dependencies are returned") {
    const std::set<EventSetupRecordKey> expected{EventSetupRecordKey::makeKey<DepRecord>()};
    REQUIRE(findDependentRecordsFor<DepOnDepRecord>() == expected);
  }

  SECTION("Repeated dependencies are returned only once") {
    const std::set<EventSetupRecordKey> expected{EventSetupRecordKey::makeKey<DummyRecord>(),
                                                 EventSetupRecordKey::makeKey<Dummy2Record>()};
    REQUIRE(findDependentRecordsFor<RepeatedDependenciesRecord>() == expected);
  }
}
