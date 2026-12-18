// Unit test of edm::rntuple_temp::RNTupleFileBlock: constructor, accessors,
// updateReaderPointers(), close(), and the fact that the readers are not owned.
#include "catch2/catch_all.hpp"

#include "DataFormats/Provenance/interface/BranchID.h"
#include "FWCore/Framework/interface/FileBlock.h"
#include "FWIO/RNTupleTempInput/interface/RNTupleFileBlock.h"

#include "TMemFile.h"

#include "ROOT/RNTuple.hxx"
#include "ROOT/RNTupleModel.hxx"
#include "ROOT/RNTupleReader.hxx"
#include "ROOT/RNTupleWriter.hxx"

#include <array>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace {
  using edm::rntuple_temp::RNTupleFileBlock;

  static_assert(!std::is_copy_constructible_v<RNTupleFileBlock>);
  static_assert(!std::is_copy_assignable_v<RNTupleFileBlock>);
  static_assert(!std::is_move_constructible_v<RNTupleFileBlock>);
  static_assert(!std::is_move_assignable_v<RNTupleFileBlock>);

  using EventLumiRunReaders = std::array<ROOT::RNTupleReader*, 3>;

  constexpr unsigned int kNumReaders = 5;
  constexpr unsigned int kEntriesPerReader = 2;

  struct Fixture {
    Fixture() : dependencies_(std::make_shared<edm::ProductDependencies>()) {
      // The file is declared before the readers, so it is destroyed after them.
      file_ = std::make_unique<TMemFile>("rntupleFileBlock_t.root", "RECREATE");
      for (unsigned int i = 0; i != kNumReaders; ++i) {
        auto name = std::string("fileBlockRNTuple") + std::to_string(i);
        {
          auto model = ROOT::RNTupleModel::Create();
          auto field = model->MakeField<int>("value");
          auto writer = ROOT::RNTupleWriter::Append(std::move(model), name, *file_);
          for (unsigned int entry = 0; entry != kEntriesPerReader; ++entry) {
            *field = static_cast<int>(entry);
            writer->Fill();
          }
        }
        std::unique_ptr<ROOT::RNTuple> anchor(file_->Get<ROOT::RNTuple>(name.c_str()));
        REQUIRE(anchor);
        readers_[i] = ROOT::RNTupleReader::Open(*anchor);
        REQUIRE(readers_[i]);
      }
      dependencies_->insertChild(edm::BranchID(11), edm::BranchID(22));
      dependencies_->insertEmpty(edm::BranchID(33));
    }

    EventLumiRunReaders firstReaders() const { return {readers_[0].get(), readers_[1].get(), readers_[2].get()}; }

    EventLumiRunReaders secondReaders() const { return {readers_[2].get(), readers_[1].get(), readers_[0].get()}; }

    RNTupleFileBlock makeBlock(int whyNotFastClonable) const {
      auto r = firstReaders();
      return RNTupleFileBlock(edm::FileFormatVersion(17),
                              r[0],
                              r[1],
                              r[2],
                              {readers_[3].get(), nullptr, readers_[4].get()},
                              {"FIRST", "NULL", "LAST"},
                              whyNotFastClonable,
                              dropped_,
                              "input.root",
                              true,
                              true,
                              dependencies_);
    }

    std::shared_ptr<RNTupleFileBlock> makeSharedBlock(int whyNotFastClonable) const {
      return std::shared_ptr<RNTupleFileBlock>(new RNTupleFileBlock(makeBlock(whyNotFastClonable)));
    }

    std::unique_ptr<TMemFile> file_;
    std::array<std::unique_ptr<ROOT::RNTupleReader>, kNumReaders> readers_;
    std::shared_ptr<edm::ProductDependencies> dependencies_;
    std::array<bool, edm::NumBranchTypes> dropped_{{true, false, true, false}};
  };

  void checkReaders(RNTupleFileBlock const& block, EventLumiRunReaders const& expected) {
    CHECK(block.eventReader() == expected[0]);
    CHECK(block.lumiReader() == expected[1]);
    CHECK(block.runReader() == expected[2]);
  }

  void checkCommon(edm::FileBlock const& block, int whyNotFastClonable, edm::ProductDependencies const* dependencies) {
    CHECK(block.fileFormatVersion().value() == 17);
    CHECK(block.whyNotFastClonable() == whyNotFastClonable);
    CHECK(block.hasNewlyDroppedBranch() == std::array<bool, edm::NumBranchTypes>{{true, false, true, false}});
    CHECK(block.fileName() == "input.root");
    CHECK(block.branchListIndexesUnchanged());
    CHECK(block.modifiedIDs());
    CHECK(&block.productDependencies() == dependencies);
  }

  void refresh(RNTupleFileBlock& block,
               EventLumiRunReaders const& readers,
               std::vector<ROOT::RNTupleReader*> processReaders,
               std::vector<std::string> names) {
    block.updateReaderPointers(readers[0], readers[1], readers[2], std::move(processReaders), std::move(names));
  }

}  // namespace

TEST_CASE("RNTupleFileBlock defaults", "[RNTupleFileBlock]") {
  RNTupleFileBlock block;
  CHECK(block.fileFormatVersion().value() == -1);
  CHECK(block.whyNotFastClonable() == edm::FileBlock::NoRootInputSource);
  for (auto dropped : block.hasNewlyDroppedBranch()) {
    CHECK_FALSE(dropped);
  }
  CHECK(block.fileName().empty());
  CHECK_FALSE(block.branchListIndexesUnchanged());
  CHECK_FALSE(block.modifiedIDs());
  CHECK(block.productDependencies().childLookup().empty());
  checkReaders(block, EventLumiRunReaders{});
  CHECK(block.processBlockReaders().empty());
  CHECK(block.processesWithProcessBlockReaders().empty());
  CHECK(block.processBlockReader("missing") == nullptr);
}

TEST_CASE("RNTupleFileBlock polymorphism", "[RNTupleFileBlock]") {
  Fixture fixture;
  auto const reasons = edm::FileBlock::FileTooOld | edm::FileBlock::EventsToBeSorted;
  std::shared_ptr<edm::FileBlock> plain = std::make_shared<edm::FileBlock>();
  CHECK(std::dynamic_pointer_cast<RNTupleFileBlock>(plain) == nullptr);

  auto derived = fixture.makeSharedBlock(reasons);
  std::shared_ptr<edm::FileBlock> base = derived;
  auto cast = std::dynamic_pointer_cast<RNTupleFileBlock>(base);
  REQUIRE(cast);
  CHECK(cast == derived);
  CHECK_FALSE(cast.owner_before(base));
  CHECK_FALSE(base.owner_before(cast));
  checkCommon(*base, reasons, fixture.dependencies_.get());
}

TEST_CASE("RNTupleFileBlock construction and shared product dependencies", "[RNTupleFileBlock]") {
  Fixture fixture;
  auto const reasons = edm::FileBlock::FileTooOld | edm::FileBlock::EventsToBeSorted;
  for (int whyNotFastClonable : {0, reasons}) {
    auto block = fixture.makeBlock(whyNotFastClonable);
    checkCommon(block, whyNotFastClonable, fixture.dependencies_.get());
    checkReaders(block, fixture.firstReaders());
    CHECK(block.processBlockReaders() ==
          std::vector<ROOT::RNTupleReader*>{fixture.readers_[3].get(), nullptr, fixture.readers_[4].get()});
    CHECK(block.processesWithProcessBlockReaders() == std::vector<std::string>{"FIRST", "NULL", "LAST"});
    CHECK(block.processBlockReader("FIRST") == fixture.readers_[3].get());
    CHECK(block.processBlockReader("NULL") == nullptr);
    CHECK(block.processBlockReader("LAST") == fixture.readers_[4].get());
    CHECK(block.processBlockReader("missing") == nullptr);
  }

  auto block = fixture.makeBlock(0);
  auto const* address = fixture.dependencies_.get();
  std::weak_ptr<edm::ProductDependencies> weak = fixture.dependencies_;
  fixture.dependencies_.reset();
  REQUIRE_FALSE(weak.expired());
  CHECK(&block.productDependencies() == address);
  auto const& lookup = block.productDependencies().childLookup();
  REQUIRE(lookup.size() == 2);
  auto parent = lookup.find(edm::BranchID(11));
  REQUIRE(parent != lookup.end());
  REQUIRE(parent->second.size() == 1);
  CHECK(parent->second.count(edm::BranchID(22)) == 1);
  auto emptyParent = lookup.find(edm::BranchID(33));
  REQUIRE(emptyParent != lookup.end());
  CHECK(emptyParent->second.empty());
}

TEST_CASE("RNTupleFileBlock refresh and repeated close", "[RNTupleFileBlock]") {
  Fixture fixture;
  auto const initialWhyNotFastClonable = edm::FileBlock::FileTooOld | edm::FileBlock::EventsToBeSorted;
  auto block = fixture.makeBlock(initialWhyNotFastClonable);
  auto const* dependencies = fixture.dependencies_.get();
  edm::FileBlock* direct = &block;

  refresh(block, fixture.secondReaders(), {fixture.readers_[4].get(), fixture.readers_[3].get()}, {"LAST", "FIRST"});
  checkReaders(block, fixture.secondReaders());
  CHECK(block.processBlockReaders() ==
        std::vector<ROOT::RNTupleReader*>{fixture.readers_[4].get(), fixture.readers_[3].get()});
  CHECK(block.processesWithProcessBlockReaders() == std::vector<std::string>{"LAST", "FIRST"});
  CHECK(block.processBlockReader("LAST") == fixture.readers_[4].get());
  CHECK(block.processBlockReader("FIRST") == fixture.readers_[3].get());
  CHECK(block.processBlockReader("NULL") == nullptr);
  checkCommon(block, initialWhyNotFastClonable, dependencies);

  refresh(block, fixture.firstReaders(), {}, {});
  CHECK(block.processBlockReaders().empty());
  CHECK(block.processesWithProcessBlockReaders().empty());
  CHECK(block.processBlockReader("FIRST") == nullptr);
  checkReaders(block, fixture.firstReaders());
  checkCommon(block, initialWhyNotFastClonable, dependencies);
  direct->close();
  direct->close();
  checkReaders(block, EventLumiRunReaders{});
  CHECK(block.processBlockReaders().empty());
  CHECK(block.processesWithProcessBlockReaders().empty());
  checkCommon(block, initialWhyNotFastClonable, dependencies);

  block.setNotFastClonable(edm::FileBlock::NoEventsInFile);
  block.setNotFastClonable(edm::FileBlock::FileTooOld);
  auto const finalWhyNotFastClonable = initialWhyNotFastClonable | edm::FileBlock::NoEventsInFile;
  checkCommon(block, finalWhyNotFastClonable, dependencies);
  refresh(block,
          fixture.secondReaders(),
          {fixture.readers_[4].get(), nullptr, fixture.readers_[3].get()},
          {"LAST", "NULL", "FIRST"});
  for (int i = 0; i != 2; ++i) {
    direct->close();
    checkReaders(block, EventLumiRunReaders{});
    CHECK(block.processBlockReaders() == std::vector<ROOT::RNTupleReader*>{nullptr, nullptr, nullptr});
    CHECK(block.processesWithProcessBlockReaders() == std::vector<std::string>{"LAST", "NULL", "FIRST"});
    CHECK(block.processBlockReader("LAST") == nullptr);
    CHECK(block.processBlockReader("NULL") == nullptr);
    CHECK(block.processBlockReader("FIRST") == nullptr);
    CHECK(block.processBlockReader("missing") == nullptr);
    checkCommon(block, finalWhyNotFastClonable, dependencies);
  }
}
