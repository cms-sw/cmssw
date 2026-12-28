#include "catch2/catch_all.hpp"

#include "FWCore/Framework/test/print_eventsetup_record_dependencies.h"
#include "FWCore/Framework/test/DepOn2Record.h"
#include "FWCore/Framework/test/DepOnDepRecord.h"
#include "FWCore/Framework/test/DepRecord.h"
#include "FWCore/Framework/test/Dummy2Record.h"
#include "FWCore/Framework/test/DummyRecord.h"

#include <sstream>
#include <string>

namespace {
  class EmptyDependenciesRecord
      : public edm::eventsetup::DependentRecordImplementation<EmptyDependenciesRecord, edm::mpl::Vector<>> {};

  class RepeatedDependenciesRecord
      : public edm::eventsetup::DependentRecordImplementation<RepeatedDependenciesRecord,
                                                              edm::mpl::Vector<DummyRecord, Dummy2Record, DummyRecord>> {
  };
}  // namespace

TYPELOOKUP_METHODS(EmptyDependenciesRecord)
TYPELOOKUP_METHODS(RepeatedDependenciesRecord)

TEST_CASE("print_eventsetup_record_dependencies", "[Framework][EventSetup]") {
  using edm::print_eventsetup_record_dependencies;
  using edm::eventsetup::EventSetupRecordKey;

  std::ostringstream output;
  const auto line = []<typename Record>(std::string const& indent = "") {
    return indent + EventSetupRecordKey::makeKey<Record>().name() + "\n";
  };

  SECTION("An independent record prints only its own name") {
    print_eventsetup_record_dependencies<DummyRecord>(output);
    REQUIRE(output.str() == line.operator()<DummyRecord>());
  }

  SECTION("An empty dependency list prints only the record name") {
    print_eventsetup_record_dependencies<EmptyDependenciesRecord>(output);
    REQUIRE(output.str() == line.operator()<EmptyDependenciesRecord>());
  }

  SECTION("A single dependency is indented by one space") {
    print_eventsetup_record_dependencies<DepRecord>(output);
    REQUIRE(output.str() == line.operator()<DepRecord>() + line.operator()<DummyRecord>(" "));
  }

  SECTION("Dependencies print in declaration order with increasing sibling indentation") {
    print_eventsetup_record_dependencies<DepOn2Record>(output);
    REQUIRE(output.str() ==
            line.operator()<DepOn2Record>() + line.operator()<DummyRecord>(" ") + line.operator()<Dummy2Record>("  "));
  }

  SECTION("Nested dependencies print depth first") {
    print_eventsetup_record_dependencies<DepOnDepRecord>(output);
    REQUIRE(output.str() ==
            line.operator()<DepOnDepRecord>() + line.operator()<DepRecord>(" ") + line.operator()<DummyRecord>("  "));
  }

  SECTION("Repeated dependencies are printed each time they are declared") {
    print_eventsetup_record_dependencies<RepeatedDependenciesRecord>(output);
    REQUIRE(output.str() == line.operator()<RepeatedDependenciesRecord>() + line.operator()<DummyRecord>(" ") +
                                line.operator()<Dummy2Record>("  ") + line.operator()<DummyRecord>("   "));
  }

  SECTION("Custom indentation is preserved for the record and its dependencies") {
    print_eventsetup_record_dependencies<DepOn2Record>(output, "> ");
    REQUIRE(output.str() == line.operator()<DepOn2Record>("> ") + line.operator()<DummyRecord>(">  ") +
                                line.operator()<Dummy2Record>(">   "));
  }
}
