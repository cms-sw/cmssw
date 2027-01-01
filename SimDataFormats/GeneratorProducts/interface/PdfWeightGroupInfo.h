#ifndef SimDataFormats_GeneratorProducts_PdfWeightGroupInfo_h
#define SimDataFormats_GeneratorProducts_PdfWeightGroupInfo_h

#include <iostream>
#include <set>
#include <unordered_map>

#include "SimDataFormats/GeneratorProducts/interface/WeightGroupInfo.h"

namespace gen {
  enum PdfUncertaintyType {
    kHessianUnc,
    kMonteCarloUnc,
    kVariationSet,
    kUnknownUnc,
  };

  class PdfWeightGroupInfo : public WeightGroupInfo {
  private:
    PdfUncertaintyType uncertaintyType_ = kUnknownUnc;
    bool hasAlphasVars_ = false;
    int alphasUpIndex_ = -1;
    int alphasDownIndex_ = -1;
    int parentLhapdfId_ = -1;
    size_t parentLhapdfSize_ = -1;
    std::string parentLhapdfError_;
    std::vector<int> lhaids_;

  public:
    static constexpr WeightType kWeightType = WeightType::kPdfWeights;
    PdfWeightGroupInfo() : WeightGroupInfo() { weightType_ = kWeightType; }
    PdfWeightGroupInfo(std::string header, std::string name) : WeightGroupInfo(std::move(header), std::move(name)) {
      weightType_ = kWeightType;
    }
    PdfWeightGroupInfo(std::string header) : WeightGroupInfo(std::move(header)) { weightType_ = kWeightType; }

    void setUncertaintyType(PdfUncertaintyType uncertaintyType) { uncertaintyType_ = uncertaintyType; }
    void setHasAlphasVariations(bool hasAlphasVars) { hasAlphasVars_ = hasAlphasVars; }
    void setAlphasUpIndex(int alphasUpIndex) { alphasUpIndex_ = alphasUpIndex; }
    void setAlphasDownIndex(int alphasDownIndex) { alphasDownIndex_ = alphasDownIndex; }
    PdfUncertaintyType uncertaintyType() const { return uncertaintyType_; }
    bool hasAlphasVariations() const { return hasAlphasVars_; }
    void addLhaid(int lhaid);
    std::vector<int>& lhaIds() { return lhaids_; }
    const std::vector<int>& lhaIds() const { return lhaids_; }

    bool isIdInParentSet(int lhaid) const {
      return parentLhapdfId_ >= 0 && lhaid >= parentLhapdfId_ &&
             static_cast<size_t>(lhaid - parentLhapdfId_) < parentLhapdfSize_;
    }
    int parentLhapdfId() const { return parentLhapdfId_; }
    void setParentLhapdfInfo(int lhaid, size_t size, const std::string& errorType);

    // need to remove
    bool containsLhapdfId(int lhaid) const { return isIdInParentSet(lhaid); }

    int alphasUpIndex() const { return alphasUpIndex_; }
    int alphasDownIndex() const { return alphasDownIndex_; }
  };
}  // namespace gen

#endif  // SimDataFormats_GeneratorProducts_PdfWeightGroupInfo_h
