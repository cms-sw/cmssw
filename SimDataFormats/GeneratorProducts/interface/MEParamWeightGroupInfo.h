#ifndef SimDataFormats_GeneratorProducts_MEParamWeightGroupInfo_h
#define SimDataFormats_GeneratorProducts_MEParamWeightGroupInfo_h

#include "SimDataFormats/GeneratorProducts/interface/WeightGroupInfo.h"

namespace gen {
  class MEParamWeightGroupInfo : public WeightGroupInfo {
  public:
    static constexpr WeightType kWeightType = WeightType::kMEParamWeights;
    MEParamWeightGroupInfo() : WeightGroupInfo() { weightType_ = kWeightType; }
    MEParamWeightGroupInfo(std::string header, std::string name) : WeightGroupInfo(header, name) {
      weightType_ = kWeightType;
    }
    MEParamWeightGroupInfo(std::string header) : MEParamWeightGroupInfo(header, header) {}
  };
}  // namespace gen

#endif  // SimDataFormats_GeneratorProducts_MEParamWeightGroupInfo_h
