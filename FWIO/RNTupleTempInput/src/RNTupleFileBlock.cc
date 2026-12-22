#include "FWIO/RNTupleTempInput/interface/RNTupleFileBlock.h"

#include <algorithm>

namespace edm::rntuple_temp {
  void RNTupleFileBlock::updateReaderPointers(ROOT::RNTupleReader* ev,
                                              ROOT::RNTupleReader* lumi,
                                              ROOT::RNTupleReader* run,
                                              std::vector<ROOT::RNTupleReader*> processBlockReaders,
                                              std::vector<std::string> processesWithProcessBlockReaders) {
    eventReader_ = ev;
    lumiReader_ = lumi;
    runReader_ = run;
    processBlockReaders_ = std::move(processBlockReaders);
    processesWithProcessBlockReaders_ = std::move(processesWithProcessBlockReaders);
  }

  ROOT::RNTupleReader* RNTupleFileBlock::processBlockReader(std::string const& processName) const {
    auto it =
        std::find(processesWithProcessBlockReaders_.begin(), processesWithProcessBlockReaders_.end(), processName);
    if (it != processesWithProcessBlockReaders_.end()) {
      auto index = std::distance(processesWithProcessBlockReaders_.begin(), it);
      return processBlockReaders_[index];
    }
    return nullptr;
  }

  void RNTupleFileBlock::close() {
    runReader_ = lumiReader_ = eventReader_ = nullptr;
    std::fill(processBlockReaders_.begin(), processBlockReaders_.end(), nullptr);
  }
}  // namespace edm::rntuple_temp
