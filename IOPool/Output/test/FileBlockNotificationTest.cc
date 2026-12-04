#include "FWCore/Framework/interface/FileBlock.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/OutputModule.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "IOPool/Common/interface/TTreeFileBlock.h"

#include "TTree.h"

#include <string>
#include <typeinfo>
#include <vector>

namespace edmtest::pool {
  // Checks tree pointers and process-tree lookups at both input-file notifications,
  // including the all-null tree view for non-Pool input.
  class FileBlockNotificationTest : public edm::one::OutputModule<edm::WatchInputFiles> {
  public:
    explicit FileBlockNotificationTest(edm::ParameterSet const& pset)
        : edm::one::OutputModuleBase(pset),
          edm::one::OutputModule<edm::WatchInputFiles>(pset),
          nullTrees_(pset.getUntrackedParameter<bool>("nullTrees")),
          expectedFileBlockKind_(pset.getUntrackedParameter<std::string>("expectedFileBlockKind")),
          expectedProcesses_(pset.getUntrackedParameter<std::vector<std::string>>("expectedProcesses")),
          expectedFiles_(pset.getUntrackedParameter<unsigned int>("expectedFiles")) {
      if (expectedFileBlockKind_ != "any" && expectedFileBlockKind_ != "ttree" && expectedFileBlockKind_ != "plain") {
        throw cms::Exception("Configuration") << "Invalid expectedFileBlockKind: " << expectedFileBlockKind_;
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      edm::one::OutputModule<edm::WatchInputFiles>::fillDescription(desc);
      desc.addUntracked<bool>("nullTrees");
      desc.addUntracked<std::string>("expectedFileBlockKind", "any")
          ->setComment("Expected FileBlock kind: 'any', 'ttree', or 'plain'.");
      desc.addUntracked<std::vector<std::string>>("expectedProcesses");
      desc.addUntracked<unsigned int>("expectedFiles");
      descriptions.addDefault(desc);
    }

  private:
    void write(edm::EventForOutput const&) override {}
    void writeLuminosityBlock(edm::LuminosityBlockForOutput const&) override {}
    void writeRun(edm::RunForOutput const&) override {}

    void check(edm::FileBlock const& fb, char const* transition) const {
      auto fail = [transition](char const* what) {
        throw cms::Exception("TestFailure") << "FileBlock " << transition << ": " << what;
      };
      auto const* treeBlock = dynamic_cast<edm::TTreeFileBlock const*>(&fb);
      if ((expectedFileBlockKind_ == "ttree" && !treeBlock) ||
          (expectedFileBlockKind_ == "plain" && typeid(fb) != typeid(edm::FileBlock))) {
        fail("unexpected FileBlock kind");
      }
      if (nullTrees_) {
        if (treeBlock &&
            (treeBlock->eventTree() || treeBlock->metaTree() || treeBlock->lumiTree() || treeBlock->lumiMetaTree() ||
             treeBlock->runTree() || treeBlock->runMetaTree() || !treeBlock->processBlockTrees().empty() ||
             !treeBlock->processesWithProcessBlockTrees().empty() || treeBlock->processBlockTree("missing"))) {
          fail("expected null trees and empty process lists");
        }
        return;
      }
      if (!treeBlock) {
        fail("expected TTreeFileBlock");
      }
      auto checkTree = [&](TTree const* tree, std::string const& name) {
        if (!tree || name != tree->GetName()) {
          fail("missing or incorrect tree");
        }
      };
      checkTree(treeBlock->eventTree(), "Events");
      checkTree(treeBlock->lumiTree(), "LuminosityBlocks");
      checkTree(treeBlock->runTree(), "Runs");
      // The current Pool format has no per-transition metadata trees.
      if (treeBlock->metaTree() || treeBlock->lumiMetaTree() || treeBlock->runMetaTree()) {
        fail("expected null per-transition metadata trees");
      }
      if (treeBlock->processesWithProcessBlockTrees() != expectedProcesses_ ||
          treeBlock->processBlockTrees().size() != expectedProcesses_.size()) {
        fail("incorrect process names or tree count");
      }
      for (unsigned int i = 0; i < expectedProcesses_.size(); ++i) {
        auto const* tree = treeBlock->processBlockTrees()[i];
        checkTree(tree, "ProcessBlocks" + expectedProcesses_[i]);
        auto const* lookup = treeBlock->processBlockTree(expectedProcesses_[i]);
        checkTree(lookup, "ProcessBlocks" + expectedProcesses_[i]);
        if (lookup != tree) {
          fail("process lookup does not match ordered tree");
        }
      }
      if (treeBlock->processBlockTree("missing")) {
        fail("unexpected tree for absent process");
      }
    }

    void respondToOpenInputFile(edm::FileBlock const& fb) override {
      if (opens_ != closes_) {
        throw cms::Exception("TestFailure") << "input opened before previous close";
      }
      check(fb, "open");
      ++opens_;
    }
    void respondToCloseInputFile(edm::FileBlock const& fb) override {
      if (opens_ != closes_ + 1) {
        throw cms::Exception("TestFailure") << "input closed without corresponding open";
      }
      check(fb, "close");
      ++closes_;
    }
    void endJob() override {
      if (opens_ != expectedFiles_ || closes_ != expectedFiles_) {
        throw cms::Exception("TestFailure")
            << "expected " << expectedFiles_ << " opens and closes, got " << opens_ << " and " << closes_;
      }
    }

    bool nullTrees_;
    std::string expectedFileBlockKind_;
    std::vector<std::string> expectedProcesses_;
    unsigned int expectedFiles_;
    unsigned int opens_ = 0;
    unsigned int closes_ = 0;
  };
}  // namespace edmtest::pool

DEFINE_FWK_MODULE(edmtest::pool::FileBlockNotificationTest);
