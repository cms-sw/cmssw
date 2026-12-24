#ifndef PhysicsTools_NanoAOD_GenWeightGroupSelection_h
#define PhysicsTools_NanoAOD_GenWeightGroupSelection_h

#include <cstddef>
#include <algorithm>
#include <vector>
#include "SimDataFormats/GeneratorProducts/interface/GenWeightInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/PdfWeightGroupInfo.h"

namespace nanoaod {
  inline bool hasPdfUncertaintyVariations(const gen::WeightGroupData& group) {
    const auto& pdf = *static_cast<const gen::PdfWeightGroupInfo*>(group.group);
    return std::any_of(pdf.lhaIds().begin(), pdf.lhaIds().end(), [&pdf](int id) {
      return id > pdf.parentLhapdfId() && pdf.isIdInParentSet(id);
    });
  }

  inline std::vector<gen::WeightGroupData> selectPdfWeightGroups(const GenWeightInfoProduct& info,
                                                                 const std::vector<int>& pdfIds,
                                                                 size_t maxGroups,
                                                                 bool fallbackToFirstPDF) {
    auto groups = pdfIds.empty() ? info.weightGroupsAndIndicesByType(gen::WeightType::kPdfWeights, -1)
                                 : info.pdfGroupsWithIndicesByLHAIDs(pdfIds);
    // In priority mode, prefer a group with actual noncentral members. A
    // complete single-member LHAPDF set still carries no uncertainty weights.
    if (maxGroups == 1) {
      const auto varied = std::find_if(groups.begin(), groups.end(), hasPdfUncertaintyVariations);
      if (varied != groups.end())
        return {*varied};
    }
    // Fall back outside pdfIds when none of them match or, in priority mode, when the matches are all
    // central-only. Prefer a group with uncertainty variations, in header order; the first PDF group is
    // only taken if nothing matched.
    if (fallbackToFirstPDF && !pdfIds.empty() && (groups.empty() || maxGroups == 1)) {
      const auto available = info.weightGroupsAndIndicesByType(gen::WeightType::kPdfWeights, -1);
      const auto varied = std::find_if(available.begin(), available.end(), hasPdfUncertaintyVariations);
      if (varied != available.end())
        groups = {*varied};
      else if (groups.empty() && !available.empty())
        groups = {available.front()};
    }
    if (groups.size() > maxGroups)
      groups.resize(maxGroups);
    return groups;
  }
}  // namespace nanoaod
#endif
