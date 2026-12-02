#ifndef GeneratorInterface_LHEInterface_WeightHelper_h
#define GeneratorInterface_LHEInterface_WeightHelper_h

#include <bits/stdc++.h>

#include <boost/algorithm/string.hpp>
#include <fstream>
#include <memory>

#include "LHAPDF/LHAPDF.h"
#include "SimDataFormats/GeneratorProducts/interface/GenWeightInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/GenWeightProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/MEParamWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/PartonShowerWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/PdfWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/ScaleWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/UnknownWeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/WeightGroupInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/WeightsInfo.h"

namespace gen {
  struct ParsedWeight {
    std::string id;
    int index;
    std::string groupname;
    std::string content;
    std::unordered_map<std::string, std::string> attributes;
    int wgtGroup_idx;
  };

  class WeightHelper {
  public:
    WeightHelper();

    template <typename T>
    std::unique_ptr<GenWeightProduct> weightProduct(const GenWeightInfoProduct& weightsInfo,
                                                    std::vector<T> weights,
                                                    double w0) const;

    void setGuessPSWeightIdx(bool guessPSWeightIdx) {
      PartonShowerWeightGroupInfo::setGuessPSWeightIdx(guessPSWeightIdx);
    }
    void addUnassociatedGroup(WeightGroupInfoContainer& weightGroups) const {
      gen::UnknownWeightGroupInfo unassoc("unassociated");
      unassoc.setDescription("Weights with missing or invalid header meta data");
      weightGroups.push_back(unassoc);
    }
    int addWeightToProduct(GenWeightProduct& product, double weight, std::string name, int weightNum, int groupIndex);
    void setDebug(bool value) { debug_ = value; }

  protected:
    bool debug_ = false;
    const unsigned int FIRST_PSWEIGHT_ENTRY = 2;
    const unsigned int DEFAULT_PSWEIGHT_LENGTH = 46;
    std::map<std::string, std::string> currWeightAttributeMap_;
    std::map<std::string, std::string> currGroupAttributeMap_;
    bool isScaleWeightGroup(const ParsedWeight& weight) const;
    bool isMEParamWeightGroup(const ParsedWeight& weight) const;
    bool isPdfWeightGroup(const ParsedWeight& weight) const;
    bool isPartonShowerWeightGroup(const ParsedWeight& weight) const;
    bool isOrphanPdfWeightGroup(ParsedWeight& weight) const;
    void updateScaleInfo(gen::ScaleWeightGroupInfo& scaleGroup, const ParsedWeight& weight) const;
    void updateMEParamInfo(const ParsedWeight& weight, int index) const;
    void updatePdfInfo(gen::PdfWeightGroupInfo& pdfGroup, const ParsedWeight& weight) const;
    void updatePartonShowerInfo(gen::PartonShowerWeightGroupInfo& psGroup, const ParsedWeight& weight) const;
    void cleanupOrphanCentralWeight(WeightGroupInfoContainer& weightGroups) const;
    bool splitPdfWeight(ParsedWeight& weight, WeightGroupInfoContainer& weightGroups) const;

    int lhapdfId(const ParsedWeight& weight, gen::PdfWeightGroupInfo& pdfGroup) const;
    std::string searchAttributes(const std::string& label, const ParsedWeight& weight) const;
    std::string searchAttributesByTag(const std::string& label, const ParsedWeight& weight) const;
    std::string searchAttributesByRegex(const std::string& label, const ParsedWeight& weight) const;

    // Possible names for the same thing
    const std::unordered_map<std::string, std::vector<std::string>> attributeNames_ = {
        {"muf", {"muF", "MUF", "muf", "facscfact"}},
        {"mur", {"muR", "MUR", "mur", "renscfact"}},
        {"pdf", {"PDF", "PDF set", "lhapdf", "pdf", "pdf set", "pdfset"}},
        {"pdf_member", {"MemberID"}},
        {"dyn", {"DYN_SCALE"}},
        {"dyn_name", {"dyn_scale_choice"}},
        {"up", {"_up", "Hi"}},
        {"down", {"_dn", "Lo"}},
        {"me_variation", {"mass", "sthw2", "width"}},
    };
    void printWeights(const WeightGroupInfoContainer& weightGroups) const;
    WeightGroup buildGroup(ParsedWeight& weight) const;
    WeightGroupInfoContainer buildGroups(std::vector<ParsedWeight>& parsedWeights, bool addUnassociatedGroup) const;
    std::string searchString(const std::string& label, const std::string& name) const;
  };

  template <typename T>
  std::unique_ptr<GenWeightProduct> WeightHelper::weightProduct(const GenWeightInfoProduct& weightsInfo,
                                                                std::vector<T> weights,
                                                                double w0) const {
    auto weightProduct = std::make_unique<GenWeightProduct>(w0);
    weightProduct->setNumWeightSets(weightsInfo.numberOfGroups());
    gen::WeightGroupData groupData = {0, nullptr};
    // size=1 happens if there are no PS weights, so the weights vector contains
    // only the central GEN weight. Size = 2 happens when Pythia produces a separate weight for the hadronization
    // In general this can also be handled by the "unassociated" group, but this avoids the requirement
    // that that setting always be true for workflows without the GenLumiInfoProduct (which can reasonably not exist
    // for special GEN workflows)
    if (!weightsInfo.numberOfGroups()) {
      if (weights.size() <= 2) {
        if constexpr (std::is_same_v<T, double>) {
          if (weights.size() == 2)
            weightProduct->setGeneratorWeightsWithoutHeader(std::move(weights));
        }
        return weightProduct;
      } else
        throw cms::Exception("WeightHelper")
            << "Found more than 2 weights in the event, but found no weight groups in the header.";
    }

    // This gets remade every event to avoid having state-dependence in the
    // helper class could think about doing caching instead
    int unassociatedIdx = weightsInfo.unassociatedIdx();
    std::unique_ptr<gen::UnknownWeightGroupInfo> unassociatedGroup;
    if (unassociatedIdx != -1)
      unassociatedGroup = std::make_unique<gen::UnknownWeightGroupInfo>("unassociated");
    // Position (group index, entry in the group) of every weight ID in the header. Only filled if
    // an event weight is not at the position the header gives it
    std::unordered_map<std::string, std::pair<size_t, int>> positionsById;
    auto findById = [&weightsInfo, &positionsById](const std::string& id) -> const std::pair<size_t, int>* {
      if (positionsById.empty()) {
        for (const auto& data : weightsInfo.allWeightGroupsInfoWithIndices()) {
          const auto ids = data.group->idsContained();
          for (size_t entry = 0; entry < ids.size(); entry++)
            positionsById.emplace(ids[entry].id, std::make_pair(data.index, static_cast<int>(entry)));
        }
      }
      auto it = positionsById.find(id);
      return it == positionsById.end() ? nullptr : &it->second;
    };

    int i = 0;
    for (const auto& weight : weights) {
      double wgtval;
      std::string wgtid;
      if constexpr (std::is_same<T, gen::WeightsInfo>::value) {
        wgtid = weight.id;
        wgtval = weight.wgt;
      } else if (std::is_same<T, double>::value) {
        wgtid = std::to_string(i);
        wgtval = weight;
      }
      // The weights are expected in the order of the header: find the weight by its position first
      int entry = -1;
      bool found = false;
      try {
        groupData = weightsInfo.containingWeightGroupInfo(i, groupData.index);
        std::string noId;
        entry = groupData.group->weightVectorEntry(noId, i);
        found = true;
      } catch (const cms::Exception& e) {
        if (debug_)
          std::cout << "WARNING: " << e.what() << std::endl;
      }
      // LHE weights have IDs, which are the definitive check. If the header has another ID at this
      // position (the weights are not in header order), place the weight by its ID instead
      if constexpr (std::is_same<T, gen::WeightsInfo>::value) {
        if (!wgtid.empty() && (!found || groupData.group->weightMetaInfo(entry).id != wgtid)) {
          found = false;
          if (const auto* position = findById(wgtid)) {
            groupData = {position->first, weightsInfo.orderedWeightGroupInfo(position->first)};
            entry = position->second;
            found = true;
          }
        }
      }
      if (!found) {
        if (unassociatedIdx == -1)
          throw cms::Exception("WeightHelper")
              << "Weight " << i << " (ID '" << wgtid << "') does not match any weight in the header";
        // Access the unassociated group separately so it can be modified
        unassociatedGroup->addContainedId(i, wgtid, wgtid);
        groupData = {static_cast<size_t>(unassociatedIdx), unassociatedGroup.get()};
        entry = groupData.group->weightVectorEntry(wgtid, i);
      }

      // TODO: is this too slow?
      if (debug_)
        std::cout << "Adding weight num " << i << " EntryNum " << entry << " to group " << groupData.index << std::endl;
      weightProduct->addWeight(wgtval, groupData.index, entry);
      i++;
    }
    return weightProduct;
  }
}  // namespace gen

#endif
