#ifndef FWCore_Framework_WillGetIfMatch_h
#define FWCore_Framework_WillGetIfMatch_h

/** \class edm::WillGetIfMatch

This is intended to be used only by the class GetterOfProducts.
See comments in the file GetterOfProducts.h.

\author W. David Dagenhart, created 6 August, 2012

*/

#include <functional>
#include "DataFormats/Provenance/interface/ProductDescription.h"
#include "FWCore/Framework/interface/EDConsumerBase.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/BranchType.h"

namespace edm {

  template <typename T, edm::TransitionAction TA, typename TR = gettoken::DefaultTransition>
  class WillGetIfMatch {
  public:
    template <typename U>
    WillGetIfMatch(U const& match, EDConsumerBase* module) : match_(match), module_(module) {}

    EDGetTokenT<T, TR> operator()(ProductDescription const& productDescription) {
      if (match_(productDescription) and edm::BranchTypeForTransition_v<TR> == productDescription.branchType()) {
        edm::InputTag tag{productDescription.moduleLabel(),
                          productDescription.productInstanceName(),
                          productDescription.processName()};
        return module_->template consumes<T, TR, TA>(tag);
      }
      return EDGetTokenT<T, TR>{};
    }

  private:
    std::function<bool(ProductDescription const&)> match_;
    EDConsumerBase* module_;
  };
}  // namespace edm
#endif
