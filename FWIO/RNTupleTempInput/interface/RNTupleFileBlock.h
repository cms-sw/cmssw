#ifndef FWIO_RNTupleTempInput_RNTupleFileBlock_h
#define FWIO_RNTupleTempInput_RNTupleFileBlock_h

#include "FWCore/Framework/interface/FileBlock.h"

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ROOT {
  class RNTupleReader;
}

namespace edm::rntuple_temp {
  class RNTupleFileBlock : public FileBlock {
  public:
    RNTupleFileBlock() = default;

    RNTupleFileBlock(FileFormatVersion const& version,
                     ROOT::RNTupleReader* ev,
                     ROOT::RNTupleReader* lumi,
                     ROOT::RNTupleReader* run,
                     std::vector<ROOT::RNTupleReader*> processBlockReaders,
                     std::vector<std::string> processesWithProcessBlockReaders,
                     int whyNotFastClonable,
                     std::array<bool, NumBranchTypes> const& hasNewlyDroppedBranch,
                     std::string const& fileName,
                     bool branchListIndexesUnchanged,
                     bool modifiedIDs,
                     std::shared_ptr<ProductDependencies const> productDependencies)
        : FileBlock(version,
                    whyNotFastClonable,
                    hasNewlyDroppedBranch,
                    fileName,
                    branchListIndexesUnchanged,
                    modifiedIDs,
                    std::move(productDependencies)),
          eventReader_(ev),
          lumiReader_(lumi),
          runReader_(run),
          processBlockReaders_(std::move(processBlockReaders)),
          processesWithProcessBlockReaders_(std::move(processesWithProcessBlockReaders)) {}

    void updateReaderPointers(ROOT::RNTupleReader* ev,
                              ROOT::RNTupleReader* lumi,
                              ROOT::RNTupleReader* run,
                              std::vector<ROOT::RNTupleReader*> processBlockReaders,
                              std::vector<std::string> processesWithProcessBlockReaders);

    ROOT::RNTupleReader* eventReader() const { return eventReader_; }
    ROOT::RNTupleReader* lumiReader() const { return lumiReader_; }
    ROOT::RNTupleReader* runReader() const { return runReader_; }
    ROOT::RNTupleReader* processBlockReader(std::string const& processName) const;
    std::vector<ROOT::RNTupleReader*> const& processBlockReaders() const { return processBlockReaders_; }
    std::vector<std::string> const& processesWithProcessBlockReaders() const {
      return processesWithProcessBlockReaders_;
    }

    void close() override;

  private:
    // RNTupleReaders are not owned.
    ROOT::RNTupleReader* eventReader_ = nullptr;
    ROOT::RNTupleReader* lumiReader_ = nullptr;
    ROOT::RNTupleReader* runReader_ = nullptr;
    // Process names and RNTupleReaders must have equal lengths and corresponding order.
    std::vector<ROOT::RNTupleReader*> processBlockReaders_;
    std::vector<std::string> processesWithProcessBlockReaders_;
  };
}  // namespace edm::rntuple_temp
#endif
