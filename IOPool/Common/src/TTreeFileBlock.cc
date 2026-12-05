#include "IOPool/Common/interface/TTreeFileBlock.h"

#include <algorithm>

namespace edm {
  void TTreeFileBlock::updateTTreePointers(TTree* ev,
                                           TTree* meta,
                                           TTree* lumi,
                                           TTree* lumiMeta,
                                           TTree* run,
                                           TTree* runMeta,
                                           std::vector<TTree*> processBlockTrees,
                                           std::vector<std::string> processesWithProcessBlockTrees) {
    eventTree_ = ev;
    metaTree_ = meta;
    lumiTree_ = lumi;
    lumiMetaTree_ = lumiMeta;
    runTree_ = run;
    runMetaTree_ = runMeta;
    processBlockTrees_ = std::move(processBlockTrees);
    processesWithProcessBlockTrees_ = std::move(processesWithProcessBlockTrees);
  }

  TTree* TTreeFileBlock::processBlockTree(std::string const& processName) const {
    auto it = std::find(processesWithProcessBlockTrees_.begin(), processesWithProcessBlockTrees_.end(), processName);
    if (it != processesWithProcessBlockTrees_.end()) {
      auto index = std::distance(processesWithProcessBlockTrees_.begin(), it);
      return processBlockTrees_[index];
    }
    return nullptr;
  }

  void TTreeFileBlock::close() {
    runMetaTree_ = lumiMetaTree_ = metaTree_ = runTree_ = lumiTree_ = eventTree_ = nullptr;
    std::fill(processBlockTrees_.begin(), processBlockTrees_.end(), nullptr);
  }
}  // namespace edm
