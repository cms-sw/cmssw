#include "GeneratorInterface/Core/interface/WeightHelper.h"

#include <iterator>
#include <regex>
#include <type_traits>

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"

namespace gen {
  WeightHelper::WeightHelper() {}

  bool WeightHelper::isScaleWeightGroup(const ParsedWeight& weight) const {
    return (weight.groupname.find("scale_variation") != std::string::npos ||
            weight.groupname.find("Central scale variation") != std::string::npos);
  }

  bool WeightHelper::isPdfWeightGroup(const ParsedWeight& weight) const {
    const std::string& name = weight.groupname;
    if (name.find("PDF_variation") != std::string::npos)
      return true;
    return LHAPDF::lookupLHAPDFID(name) != -1;
  }

  bool WeightHelper::isPartonShowerWeightGroup(const ParsedWeight& weight) const {
    if (gen::PartonShowerWeightGroupInfo::isHerwigVariationName(weight.content))
      return true;
    const std::string& groupname = boost::to_lower_copy(weight.groupname);
    std::vector<std::string> psNames = {"isr", "fsr", "nominal", "baseline", "emission"};
    for (const auto& name : psNames) {
      if (groupname.find(name) != std::string::npos)
        return true;
    }
    return false;
  }

  bool WeightHelper::isOrphanPdfWeightGroup(ParsedWeight& weight) const {
    std::pair<std::string, int> pairLHA;
    CMS_SA_ALLOW try { pairLHA = LHAPDF::lookupPDF(stoi(searchAttributes("pdf", weight))); } catch (...) {
      return false;
    }

    if (!pairLHA.first.empty() && pairLHA.second == 0) {
      weight.groupname = std::string(pairLHA.first);
      return true;
    } else {
      return false;
    }
  }

  bool WeightHelper::isMEParamWeightGroup(const ParsedWeight& weight) const {
    return (weight.groupname.find("mg_reweighting") != std::string::npos ||
            weight.groupname.find("variation") != std::string::npos);
    // variation used for blanket of all variations, might need to change
  }

  std::string WeightHelper::searchAttributes(const std::string& label, const ParsedWeight& weight) const {
    std::string attribute = searchAttributesByTag(label, weight);
    return attribute.empty() ? searchAttributesByRegex(label, weight) : attribute;
  }

  std::string WeightHelper::searchAttributesByTag(const std::string& label, const ParsedWeight& weight) const {
    auto& attributes = weight.attributes;
    for (const auto& lab : attributeNames_.at(label)) {
      if (attributes.find(lab) != attributes.end()) {
        return boost::algorithm::trim_copy_if(attributes.at(lab), boost::is_any_of("\""));
      }
    }
    return "";
  }

  std::string WeightHelper::searchAttributesByRegex(const std::string& label, const ParsedWeight& weight) const {
    auto& content = weight.content;
    std::smatch match;
    for (const auto& lab : attributeNames_.at(label)) {
      std::regex floatExpr(lab + "\\s*=\\s*([0-9.]+(?:[eE][+-]?[0-9]+)?)");
      std::regex strExpr(lab + "\\s*=\\s*([^=]+)");
      if (std::regex_search(content, match, floatExpr)) {
        return boost::algorithm::trim_copy(match.str(1));
      } else if (std::regex_search(content, match, strExpr)) {
        return boost::algorithm::trim_copy(match.str(1));
      }
    }
    return "";
  }

  void WeightHelper::updateScaleInfo(gen::ScaleWeightGroupInfo& scaleGroup, const ParsedWeight& weight) const {
    std::string muRText = searchAttributes("mur", weight);
    std::string muFText = searchAttributes("muf", weight);
    std::string dynNumText = searchAttributes("dyn", weight);
    float muR, muF;
    try {
      muR = std::stof(muRText);
      muF = std::stof(muFText);
    } catch (std::invalid_argument& e) {
      if (debug_)
        std::cout << "Tried to convert (" << muRText << ", " << muFText << ") to a float" << std::endl;
      scaleGroup.setWeightIsCorrupt();
      return;
      /// do something
    }

    if (dynNumText.empty()) {
      int ret = scaleGroup.setMuRMuFIndex(weight.index, weight.id, muR, muF);
      if (ret == 1 && debug_)
        std::cout << "ScaleWeightGroupInfo::setMuRMuFIndex(): invalid values found: " << muR << " "
                  << ScaleWeightGroupInfo::isValidValue(muR) << ", " << muF << " "
                  << ScaleWeightGroupInfo::isValidValue(muF) << std::endl;
    } else {
      std::string dynType = searchAttributes("dyn_name", weight);
      try {
        int dynNum = std::stoi(dynNumText);
        scaleGroup.setDyn(weight.index, weight.id, muR, muF, dynNum, dynType);
      } catch (std::invalid_argument& e) {
        if (debug_)
          std::cout << "Tried to convert (" << dynNumText << ") to an int" << std::endl;
        scaleGroup.setWeightIsCorrupt();
        /// do something here
      }
    }

    if (scaleGroup.lhaid() == -1) {
      std::string lhaidText = searchAttributes("pdf", weight);
      try {
        scaleGroup.setLhaid(std::stoi(lhaidText));
      } catch (std::invalid_argument& e) {
        scaleGroup.setLhaid(-1);
        // do something here
      }
    }
  }

  int WeightHelper::lhapdfId(const ParsedWeight& weight, gen::PdfWeightGroupInfo& pdfGroup) const {
    std::string lhaidText = searchAttributes("pdf", weight);

    if (debug_)
      std::cout << "Looking for LHAPDF info in ID " << lhaidText << std::endl;

    if (!lhaidText.empty()) {
      try {
        const int lhaid = std::stoi(lhaidText);
        // XML PDF attributes already identify an individual member. In the
        // flattened MadGraph text, PDF instead names the set and MemberID
        // selects its member. Do not apply the text offset to an XML ID.
        const auto memberText = searchAttributes("pdf_member", weight);
        if (searchAttributesByTag("pdf", weight).empty() && !memberText.empty()) {
          const int member = std::stoi(memberText);
          const auto setName = LHAPDF::lookupPDF(lhaid).first;
          if (member < 0 || member >= static_cast<int>(LHAPDF::getPDFSet(setName).size()))
            throw cms::Exception("InvalidPDFMember")
                << "MemberID=" << member << " is outside LHAPDF set " << setName << " (PDF=" << lhaid << ").";
          return LHAPDF::lookupLHAPDFID(setName, member);
        }
        return lhaid;
      } catch (std::invalid_argument& e) {
        pdfGroup.setIsWellFormed(false);
      }
    } else if (!pdfGroup.lhaIds().empty()) {
      return pdfGroup.lhaIds().back() + 1;
    } else {
      if (debug_)
        std::cout << "Looking up LHAPDF ID from name" << weight.groupname << std::endl;
      return LHAPDF::lookupLHAPDFID(weight.groupname);
    }
    return -1;
  }

  void WeightHelper::updatePdfInfo(gen::PdfWeightGroupInfo& pdfGroup, const ParsedWeight& weight) const {
    int lhaid = lhapdfId(weight, pdfGroup);
    if (debug_)
      std::cout << "LHAID identified as " << lhaid << std::endl;
    if (pdfGroup.parentLhapdfId() < 0) {
      const auto [setName, member] = LHAPDF::lookupPDF(lhaid);
      const int parentId = lhaid - member;
      const auto& set = LHAPDF::getPDFSet(setName);
      pdfGroup.setParentLhapdfInfo(parentId, set.size(), set.errorType());

      std::string description = "";
      if (pdfGroup.uncertaintyType() == gen::kHessianUnc)
        description += "Hessian ";
      else if (pdfGroup.uncertaintyType() == gen::kMonteCarloUnc)
        description += "Monte Carlo ";
      description += "Uncertainty sets for LHAPDF set " + setName;
      description += " with LHAID = " + std::to_string(parentId);
      description += "; ";

      pdfGroup.appendDescription(description);
    }
    // after setup parent info, add lhaid
    pdfGroup.addLhaid(lhaid);
  }

  void WeightHelper::updatePartonShowerInfo(gen::PartonShowerWeightGroupInfo& psGroup,
                                            const ParsedWeight& weight) const {
    if (gen::PartonShowerWeightGroupInfo::isHerwigVariationName(weight.content)) {
      psGroup.setIsWellFormed(psGroup.weightIndexFromLabel("nominal") >= 0);
      psGroup.setDescription("Herwig parton-shower variations: Con/Def/Red High/Low for All/Hard/Secondary showers. ");
    }
    if (psGroup.nIdsContained() == DEFAULT_PSWEIGHT_LENGTH && !psGroup.nameIsHerwigSyntax()) {
      psGroup.setIsWellFormed(true);
      psGroup.cacheWeightIndicesByLabel();
    }
    // e.g., isr:murfac=2.0, or isr.murfac=2.0 for Pythia >= 8.310
    const std::string& name = weight.content;
    bool pythiaSeparator =
        name.find(':') != std::string::npos || name.rfind("isr.", 0) == 0 || name.rfind("fsr.", 0) == 0;
    if (pythiaSeparator && name.find('=') != std::string::npos)
      psGroup.setNameIsPythiaSyntax(true);
  }

  bool WeightHelper::splitPdfWeight(ParsedWeight& weight, WeightGroupInfoContainer& weightGroups) const {
    if (auto* pdfGroup = std::get_if<gen::PdfWeightGroupInfo>(&weightGroups[weight.wgtGroup_idx])) {
      int lhaid = lhapdfId(weight, *pdfGroup);
      if (lhaid > 0 && !pdfGroup->isIdInParentSet(lhaid) && pdfGroup->parentLhapdfId() > 0) {
        weightGroups.push_back(buildGroup(weight));
        weight.wgtGroup_idx++;
        return true;
      }
    }
    return false;
  }

  void WeightHelper::cleanupOrphanCentralWeight(WeightGroupInfoContainer& weightGroups) const {
    // Find the scale weight group that is missing its central weight
    auto scaleIt = std::find_if(std::begin(weightGroups), std::end(weightGroups), [](auto& entry) {
      auto* scaleGroup = std::get_if<gen::ScaleWeightGroupInfo>(&entry);
      return scaleGroup && !scaleGroup->containsCentralWeight();
    });
    if (scaleIt == std::end(weightGroups))
      return;

    // The groups found below are removed after the loop, so this reference stays valid
    auto& scaleGroup = std::get<gen::ScaleWeightGroupInfo>(*scaleIt);

    std::vector<size_t> toRemove;
    for (size_t i = 0; i < weightGroups.size(); i++) {
      if (auto* pdfGroupPtr = std::get_if<gen::PdfWeightGroupInfo>(&weightGroups[i])) {
        auto& pdfGroup = *pdfGroupPtr;
        // These are weights that contain nothing but a single central weight,
        // because some versions of madgraph write the central weight separately
        if (pdfGroup.nIdsContained() == 1 && pdfGroup.parentLhapdfId() == scaleGroup.lhaid()) {
          toRemove.push_back(i);
          const auto& weightInfo = pdfGroup.weightMetaInfo(0);
          int ret = scaleGroup.addContainedId(weightInfo.globalIndex, weightInfo.id, weightInfo.label, 1, 1);
          if (ret == 2 && debug_) {
            std::cout << "ScaleWeightGroupInfo::setMuRMuFIndex(): missing index, full list is: ";
            std::copy(scaleGroup.muIndices().begin(),
                      scaleGroup.muIndices().end(),
                      std::ostream_iterator<size_t>(std::cout, ","));
            std::cout << std::endl;
          }
        }
      }
    }
    // Indices are guaranteed to be unique, delete from high to low to avoid
    // changing indices
    std::sort(std::begin(toRemove), std::end(toRemove), std::greater<size_t>());
    for (auto i : toRemove) {
      weightGroups.erase(std::begin(weightGroups) + i);
    }
  }

  void WeightHelper::printWeights(const WeightGroupInfoContainer& weightGroups) const {
    // checks
    unsigned int i = 0;
    for (const auto& entry : weightGroups) {
      const auto& group = gen::weightGroupBase(entry);
      std::cout << std::boolalpha << i << ": " << group.name() << " ["
                << static_cast<std::underlying_type<gen::WeightType>::type>(group.weightType()) << "] ("
                << group.firstId() << "-" << group.lastId() << "): " << group.isWellFormed() << std::endl;
      if (const auto* groupScalePtr = std::get_if<gen::ScaleWeightGroupInfo>(&entry)) {
        const auto& groupScale = *groupScalePtr;
        std::cout << groupScale.centralIndex() << " ";
        std::cout << groupScale.muR1muF2Index() << " ";
        std::cout << groupScale.muR1muF05Index() << " ";
        std::cout << groupScale.muR2muF1Index() << " ";
        std::cout << groupScale.muR2muF2Index() << " ";
        std::cout << groupScale.muR2muF05Index() << " ";
        std::cout << groupScale.muR05muF1Index() << " ";
        std::cout << groupScale.muR05muF2Index() << " ";
        std::cout << groupScale.muR05muF05Index() << " \n";
        for (auto& name : groupScale.dynNames()) {
          std::cout << name << ": ";
          std::cout << groupScale.scaleIndex(1.0, 1.0, name) << " ";
          std::cout << groupScale.scaleIndex(1.0, 2.0, name) << " ";
          std::cout << groupScale.scaleIndex(1.0, 0.5, name) << " ";
          std::cout << groupScale.scaleIndex(2.0, 1.0, name) << " ";
          std::cout << groupScale.scaleIndex(2.0, 2.0, name) << " ";
          std::cout << groupScale.scaleIndex(2.0, 0.5, name) << " ";
          std::cout << groupScale.scaleIndex(0.5, 1.0, name) << " ";
          std::cout << groupScale.scaleIndex(0.5, 2.0, name) << " ";
          std::cout << groupScale.scaleIndex(0.5, 0.5, name) << "\n";
        }

      } else if (std::holds_alternative<gen::PdfWeightGroupInfo>(entry)) {
        std::cout << group.description() << "\n";
      } else if (const auto* groupPS = std::get_if<gen::PartonShowerWeightGroupInfo>(&entry)) {
        groupPS->printVariables();
      }
      ++i;
    }
  }

  WeightGroup WeightHelper::buildGroup(ParsedWeight& weight) const {
    if (debug_) {
      std::cout << "Building group for weight group " << weight.groupname << std::endl;
      std::cout << "    weight content is " << weight.content << std::endl;
    }
    if (isScaleWeightGroup(weight)) {
      if (debug_)
        std::cout << "Weight type is scale\n";
      return ScaleWeightGroupInfo(weight.groupname);
    } else if (isPdfWeightGroup(weight)) {
      if (debug_)
        std::cout << "Weight type is PDF\n";
      return PdfWeightGroupInfo(weight.groupname);
    } else if (isMEParamWeightGroup(weight)) {
      if (debug_)
        std::cout << "Weight type is MEParam\n";
      return MEParamWeightGroupInfo(weight.groupname);
    } else if (isPartonShowerWeightGroup(weight)) {
      if (debug_)
        std::cout << "Weight type is parton shower\n";
      PartonShowerWeightGroupInfo group("shower");
      group.setGuessPSWeightIdx(guessPSWeightIdx_);
      return group;
    } else if (isOrphanPdfWeightGroup(weight)) {
      if (debug_)
        std::cout << "Weight type is PDF\n";
      return PdfWeightGroupInfo(weight.groupname);
    }
    if (debug_) {
      std::cout << "Weight type is unknown\n";
      std::cout << "Group name is " << weight.groupname << std::endl;
    }

    return UnknownWeightGroupInfo(weight.groupname);
  }

  WeightGroupInfoContainer WeightHelper::buildGroups(std::vector<ParsedWeight>& parsedWeights,
                                                     bool addUnassociated) const {
    WeightGroupInfoContainer weightGroups;
    int groupOffset = 0;
    std::unordered_map<int, int> resolvedGroupIndices;
    for (auto& weight : parsedWeights) {
      const int parsedGroupIndex = weight.wgtGroup_idx;
      // Generator names can return to an earlier group (nominal, embedded LHE,
      // then shower variations). Splitting an intervening PDF group must not
      // shift that earlier group's index.
      const auto resolved = resolvedGroupIndices.find(parsedGroupIndex);
      weight.wgtGroup_idx = resolved == resolvedGroupIndices.end() ? parsedGroupIndex + groupOffset : resolved->second;
      if (debug_) {
        std::cout << "Building group for weight " << weight.content << std::endl;
        std::cout << "    group " << weight.groupname << std::endl;
        std::cout << "    group index " << weight.wgtGroup_idx << std::endl;
      }

      int numGroups = static_cast<int>(weightGroups.size());
      if (weight.wgtGroup_idx == numGroups) {
        weightGroups.push_back(buildGroup(weight));
      } else if (weight.wgtGroup_idx >= numGroups)
        throw cms::Exception("Invalid group index " + std::to_string(weight.wgtGroup_idx));

      // split PDF groups
      if (splitPdfWeight(weight, weightGroups))
        groupOffset++;
      resolvedGroupIndices[parsedGroupIndex] = weight.wgtGroup_idx;

      auto& group = weightGroups[weight.wgtGroup_idx];
      gen::weightGroupBase(group).addContainedId(weight.index, weight.id, weight.content);
      if (auto* scaleGroup = std::get_if<gen::ScaleWeightGroupInfo>(&group))
        updateScaleInfo(*scaleGroup, weight);
      else if (auto* pdfGroup = std::get_if<gen::PdfWeightGroupInfo>(&group))
        updatePdfInfo(*pdfGroup, weight);
      else if (auto* psGroup = std::get_if<gen::PartonShowerWeightGroupInfo>(&group))
        updatePartonShowerInfo(*psGroup, weight);
    }
    if (debug_) {
      std::cout << "Groups BEFORE cleanup:" << std::endl;
      printWeights(weightGroups);
    }
    cleanupOrphanCentralWeight(weightGroups);
    for (auto& entry : weightGroups) {
      auto* reweightGroup = std::get_if<gen::MEParamWeightGroupInfo>(&entry);
      if (!reweightGroup || reweightGroup->nIdsContained() == 0)
        continue;
      // Parameter groups are lists of named variations, with no scale/PDF grid to reconstruct.
      std::string description =
          "Matrix-element parameter weights for " + reweightGroup->name() + " (w_var / w_nominal); ";
      for (const auto& weight : reweightGroup->idsContained()) {
        std::string label = boost::algorithm::trim_copy(weight.label);
        boost::replace_all(label, "\n", " ");
        description += "[" + std::to_string(weight.localIndex) + "] " + weight.id + ": " + label + "; ";
      }
      reweightGroup->setDescription(description);
      reweightGroup->setIsWellFormed(true);
    }
    if (addUnassociated) {
      addUnassociatedGroup(weightGroups);
    }
    if (debug_) {
      std::cout << "Groups AFTER cleanup:" << std::endl;
      printWeights(weightGroups);
    }
    return weightGroups;
  }

}  // namespace gen
