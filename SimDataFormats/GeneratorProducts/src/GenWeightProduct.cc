#include "SimDataFormats/GeneratorProducts/interface/GenWeightProduct.h"

#include <algorithm>
#include <utility>

#include "SimDataFormats/GeneratorProducts/interface/GenWeightInfoProduct.h"

namespace {
  struct IndexedWeight {
    const gen::WeightMetaInfo* metadata;
    double value;
  };

  std::vector<IndexedWeight> weightsInHeaderOrder(const WeightsContainer& weights, const GenWeightInfoProduct& info) {
    std::vector<IndexedWeight> ordered;
    ordered.reserve(info.numberOfWeights());
    for (const auto& [groupIndex, group] : info.allWeightGroupsInfoWithIndices()) {
      const auto& values = weights.at(groupIndex);
      if (values.size() > group->nIdsContained())
        throw cms::Exception("GenWeightProduct") << "Weights in group " << group->name() << " have no header metadata.";
      for (size_t entry = 0; entry < values.size(); ++entry)
        ordered.push_back({&group->weightMetaInfo(entry), values[entry]});
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
      return a.metadata->globalIndex < b.metadata->globalIndex;
    });
    return ordered;
  }
}  // namespace

std::vector<gen::WeightsInfo> GenWeightProduct::lheWeightsInHeaderOrder(const GenWeightInfoProduct& info) const {
  const auto ordered = weightsInHeaderOrder(weightsVector_, info);
  std::vector<gen::WeightsInfo> result;
  result.reserve(ordered.size());
  for (const auto& weight : ordered)
    result.emplace_back(weight.metadata->id, weight.value);
  return result;
}

std::vector<double> GenWeightProduct::generatorWeightsInInputOrder(const GenWeightInfoProduct& info) const {
  if (!info.numberOfGroups())
    return weightsVector_.empty() ? std::vector<double>() : weightsVector_.front();

  const auto ordered = weightsInHeaderOrder(weightsVector_, info);
  std::vector<double> result;
  result.reserve(ordered.size());
  for (const auto& weight : ordered)
    result.push_back(weight.value);
  return result;
}
