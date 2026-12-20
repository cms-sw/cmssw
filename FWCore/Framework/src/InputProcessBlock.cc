#include "FWCore/Framework/interface/InputProcessBlock.h"
#include "FWCore/Framework/interface/ProcessBlockPrincipal.h"

namespace edm {

  InputProcessBlock::InputProcessBlock(ProcessBlockPrincipal const& pbp,
                                       ModuleDescription const& md,
                                       ModuleCallingContext const* moduleCallingContext,
                                       bool isAtEnd)
      : provRecorder_(pbp, md, isAtEnd), moduleCallingContext_(moduleCallingContext) {}

  void InputProcessBlock::setProducer(ProducerBase const* iProducer) {
    provRecorder_.setProducer(iProducer);
    //set appropriate size
    putProducts_.resize(provRecorder_.putTokenIndexToProductResolverIndex().size());
  }

  InputProcessBlock::CacheIdentifier_t InputProcessBlock::cacheIdentifier() const {
    return processBlockPrincipal().cacheIdentifier();
  }

  std::string const& InputProcessBlock::processName() const { return processBlockPrincipal().processName(); }

  ProcessBlockPrincipal const& InputProcessBlock::processBlockPrincipal() const {
    return dynamic_cast<ProcessBlockPrincipal const&>(provRecorder_.principal());
  }

  void InputProcessBlock::commit_(std::vector<edm::ProductResolverIndex> const& iShouldPut) {
    ProcessBlockPrincipal const& pbp = processBlockPrincipal();
    size_t nPut = 0;
    for (size_t i = 0; i < putProducts().size(); ++i) {
      auto& product = get_underlying_safe(putProducts()[i]);
      if (product) {
        pbp.put(provRecorder_.putTokenIndexToProductResolverIndex()[i], std::move(product));
        ++nPut;
      }
    }

    auto sz = iShouldPut.size();
    if (sz != 0 and sz != nPut) {
      //some were missed
      auto& principal = provRecorder_.principal();
      for (auto index : iShouldPut) {
        auto resolver = principal.getProductResolverByIndex(index);
        if (not resolver->productResolved() and isEndTransition(provRecorder_.transition()) ==
                                                    resolver->productDescription().availableOnlyAtEndTransition()) {
          resolver->putProduct(std::unique_ptr<WrapperBase>());
        }
      }
    }

    // the cleanup is all or none
    putProducts().clear();
  }

}  // namespace edm
