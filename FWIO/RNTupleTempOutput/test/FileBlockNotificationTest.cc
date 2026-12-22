#include "FWCore/Framework/interface/FileBlock.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/OutputModule.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWIO/RNTupleTempInput/interface/RNTupleFileBlock.h"

#include "ROOT/RNTupleReader.hxx"

#include <string>
#include <typeinfo>
#include <vector>

namespace edmtest::rntuple_temp {
  // Checks RNTuple reader pointers and process-block reader lookups at both input-file
  // notifications, including the all-null reader view for non-RNTuple input.
  class FileBlockNotificationTestOutputModule final : public edm::one::OutputModule<edm::WatchInputFiles> {
  public:
    explicit FileBlockNotificationTestOutputModule(edm::ParameterSet const& pset)
        : edm::one::OutputModuleBase(pset),
          edm::one::OutputModule<edm::WatchInputFiles>(pset),
          nullReaders_(pset.getUntrackedParameter<bool>("nullReaders")),
          expectedFileBlockKind_(pset.getUntrackedParameter<std::string>("expectedFileBlockKind")),
          expectedProcesses_(pset.getUntrackedParameter<std::vector<std::string>>("expectedProcesses")),
          expectedFiles_(pset.getUntrackedParameter<unsigned int>("expectedFiles")) {
      if (expectedFileBlockKind_ != "any" && expectedFileBlockKind_ != "rntuple" && expectedFileBlockKind_ != "plain") {
        throw cms::Exception("Configuration") << "Invalid expectedFileBlockKind: " << expectedFileBlockKind_;
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      edm::one::OutputModule<edm::WatchInputFiles>::fillDescription(desc);
      desc.addUntracked<bool>("nullReaders");
      desc.addUntracked<std::string>("expectedFileBlockKind", "any")
          ->setComment("Expected FileBlock kind: 'any', 'rntuple', or 'plain'.");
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
      auto const* rntupleBlock = dynamic_cast<edm::rntuple_temp::RNTupleFileBlock const*>(&fb);
      if ((expectedFileBlockKind_ == "rntuple" && !rntupleBlock) ||
          (expectedFileBlockKind_ == "plain" && typeid(fb) != typeid(edm::FileBlock))) {
        fail("unexpected FileBlock kind");
      }
      if (nullReaders_) {
        if (rntupleBlock && (rntupleBlock->eventReader() || rntupleBlock->lumiReader() || rntupleBlock->runReader() ||
                             !rntupleBlock->processBlockReaders().empty() ||
                             !rntupleBlock->processesWithProcessBlockReaders().empty() ||
                             rntupleBlock->processBlockReader("missing"))) {
          fail("expected null readers and empty process lists");
        }
        return;
      }
      if (!rntupleBlock) {
        fail("expected RNTupleFileBlock");
      }
      auto checkReader = [&](ROOT::RNTupleReader* reader, std::string const& name) {
        if (!reader || name != reader->GetDescriptor().GetName()) {
          fail("missing or incorrect reader");
        }
      };
      checkReader(rntupleBlock->eventReader(), "Events");
      checkReader(rntupleBlock->lumiReader(), "LuminosityBlocks");
      checkReader(rntupleBlock->runReader(), "Runs");
      if (rntupleBlock->processesWithProcessBlockReaders() != expectedProcesses_ ||
          rntupleBlock->processBlockReaders().size() != expectedProcesses_.size()) {
        fail("incorrect process names or reader count");
      }
      for (unsigned int i = 0; i < expectedProcesses_.size(); ++i) {
        auto* reader = rntupleBlock->processBlockReaders()[i];
        checkReader(reader, "ProcessBlocks" + expectedProcesses_[i]);
        auto* lookup = rntupleBlock->processBlockReader(expectedProcesses_[i]);
        checkReader(lookup, "ProcessBlocks" + expectedProcesses_[i]);
        if (lookup != reader) {
          fail("process lookup does not match ordered reader");
        }
      }
      if (rntupleBlock->processBlockReader("missing")) {
        fail("unexpected reader for absent process");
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

    bool nullReaders_;
    std::string expectedFileBlockKind_;
    std::vector<std::string> expectedProcesses_;
    unsigned int expectedFiles_;
    unsigned int opens_ = 0;
    unsigned int closes_ = 0;
  };
}  // namespace edmtest::rntuple_temp

DEFINE_FWK_MODULE(edmtest::rntuple_temp::FileBlockNotificationTestOutputModule);
