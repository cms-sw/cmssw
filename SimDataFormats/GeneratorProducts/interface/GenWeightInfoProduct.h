#ifndef SimDataFormats_GeneratorProducts_GenWeightInfoProduct_h
#define SimDataFormats_GeneratorProducts_GenWeightInfoProduct_h

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

#include "FWCore/Utilities/interface/Exception.h"
#include "SimDataFormats/GeneratorProducts/interface/MEParamWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/PartonShowerWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/PdfWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/ScaleWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/UnknownWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/WeightGroupInfo.h"

namespace gen {
  struct WeightGroupData {
    size_t index;
    const gen::WeightGroupInfo* group;
  };

  // Position of a group in the per-type vectors of the GenWeightInfoProduct
  struct WeightGroupLocation {
    WeightType type;
    uint32_t index;
  };

  // Transient container used while the groups are built from the header (never persisted)
  typedef std::variant<UnknownWeightGroupInfo,
                       ScaleWeightGroupInfo,
                       PdfWeightGroupInfo,
                       MEParamWeightGroupInfo,
                       PartonShowerWeightGroupInfo>
      WeightGroup;
  typedef std::vector<WeightGroup> WeightGroupInfoContainer;

  inline WeightGroupInfo& weightGroupBase(WeightGroup& group) {
    return std::visit([](auto& g) -> WeightGroupInfo& { return g; }, group);
  }
  inline const WeightGroupInfo& weightGroupBase(const WeightGroup& group) {
    return std::visit([](const auto& g) -> const WeightGroupInfo& { return g; }, group);
  }
}  // namespace gen

class GenWeightInfoProduct {
public:
  GenWeightInfoProduct() {}
  GenWeightInfoProduct(const gen::WeightGroupInfoContainer& weightGroups);

  const std::vector<gen::WeightGroupData> allWeightGroupsInfoWithIndices() const;
  gen::WeightGroupData containingWeightGroupInfo(int index, size_t startSearch = 0) const;
  const gen::WeightGroupInfo* orderedWeightGroupInfo(int index) const;
  // The group at the given index as its concrete type; throws if the group has another type
  template <typename T>
  const T& weightGroup(size_t index) const;
  std::vector<gen::WeightGroupData> weightGroupsByType(gen::WeightType type) const;
  std::vector<int> weightGroupIndicesByType(gen::WeightType type) const;
  std::vector<gen::WeightGroupData> weightGroupsAndIndicesByType(gen::WeightType type, int maxStore = -1) const;
  std::optional<gen::WeightGroupData> pdfGroupWithIndexByLHAID(int lhaid) const;
  std::vector<gen::WeightGroupData> pdfGroupsWithIndicesByLHAIDs(const std::vector<int>& lhaids) const;
  void addWeightGroupInfo(const gen::WeightGroup& info);
  const int numberOfGroups() const { return order_.size(); }
  // If there are unassociated weights, the number of filled groups will be less
  // than the number of groups, because the unassociated group can't be filled.
  // Likewise the number of weights in the GenWeightInfoProduct product will be
  // less than the number of weights in the event
  const int numberOfFilledGroups() const;
  const int numberOfWeights() const;
  const int unassociatedIdx() const { return unassociatedIdx_; }

private:
  const gen::WeightGroupInfo& group(size_t index) const;
  // The per-type vectors, in the order of the alternatives of gen::WeightGroup. This is the only
  // place that lists them: the lookups by type are built on it. Static so that one list serves both
  // the const and the non-const access
  template <typename Self>
  static auto allGroups(Self& self) {
    return std::tie(
        self.unknownGroups_, self.scaleGroups_, self.pdfGroups_, self.meParamGroups_, self.partonShowerGroups_);
  }
  template <typename T>
  std::vector<T>& groupsOfType() {
    return std::get<std::vector<T>&>(allGroups(*this));
  }
  template <typename T>
  const std::vector<T>& groupsOfType() const {
    return std::get<const std::vector<T>&>(allGroups(*this));
  }

  // The groups are stored by type; order_ gives their position in the event weight vector
  std::vector<gen::UnknownWeightGroupInfo> unknownGroups_;
  std::vector<gen::ScaleWeightGroupInfo> scaleGroups_;
  std::vector<gen::PdfWeightGroupInfo> pdfGroups_;
  std::vector<gen::MEParamWeightGroupInfo> meParamGroups_;
  std::vector<gen::PartonShowerWeightGroupInfo> partonShowerGroups_;
  std::vector<gen::WeightGroupLocation> order_;
  int unassociatedIdx_ = -1;
};

template <typename T>
const T& GenWeightInfoProduct::weightGroup(size_t index) const {
  if (index >= order_.size() || order_[index].type != T::kWeightType)
    throw cms::Exception("GenWeightInfoProduct") << "Weight group " << index << " is not of the requested type";
  return groupsOfType<T>().at(order_[index].index);
}

#endif  // SimDataFormats_GeneratorProducts_GenWeightInfoProduct_h
