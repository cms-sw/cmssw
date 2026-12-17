#include "SimDataFormats/GeneratorProducts/interface/PdfWeightGroupInfo.h"

namespace gen {
  void PdfWeightGroupInfo::addLhaid(int lhaid) {
    lhaids_.push_back(lhaid);
    if (lhaids_.size() == parentLhapdfSize_)
      setIsWellFormed(true);
    else
      setIsWellFormed(false);
  }

  void PdfWeightGroupInfo::setParentLhapdfInfo(int lhaid, size_t size, const std::string& errorType) {
    parentLhapdfId_ = lhaid;
    parentLhapdfSize_ = size;
    parentLhapdfError_ = errorType;
    // Combined error sets append parameter variations, e.g. symmhessian+as.
    const auto coreErrorType = parentLhapdfError_.substr(0, parentLhapdfError_.find('+'));
    if (coreErrorType == "hessian" || coreErrorType == "symmhessian")
      uncertaintyType_ = kHessianUnc;
    else if (coreErrorType == "replicas")
      uncertaintyType_ = kMonteCarloUnc;
    else
      uncertaintyType_ = kUnknownUnc;
  }

}  // namespace gen
