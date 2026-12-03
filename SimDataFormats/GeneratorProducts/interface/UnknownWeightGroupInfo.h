#ifndef SimDataFormats_GeneratorProducts_UnknownWeightGroupInfo_h
#define SimDataFormats_GeneratorProducts_UnknownWeightGroupInfo_h

#include "SimDataFormats/GeneratorProducts/interface/WeightGroupInfo.h"

namespace gen {
  class UnknownWeightGroupInfo : public WeightGroupInfo {
  public:
    static constexpr WeightType kWeightType = WeightType::kUnknownWeights;
    UnknownWeightGroupInfo() : WeightGroupInfo() { weightType_ = kWeightType; }
    UnknownWeightGroupInfo(std::string header, std::string name) : WeightGroupInfo(header, name) {
      weightType_ = kWeightType;
      isWellFormed_ = false;
    }
    UnknownWeightGroupInfo(std::string header) : WeightGroupInfo(header) {
      weightType_ = kWeightType;
      isWellFormed_ = false;
    }
  };
}  // namespace gen

#endif  // SimDataFormats_GeneratorProducts_UnknownWeightGroupInfo_h
