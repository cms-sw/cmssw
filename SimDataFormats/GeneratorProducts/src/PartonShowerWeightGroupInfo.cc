#include "SimDataFormats/GeneratorProducts/interface/PartonShowerWeightGroupInfo.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <string_view>

namespace gen {
  PartonShowerWeightGroupInfo::PartonShowerWeightGroupInfo(std::string header, std::string name)
      : WeightGroupInfo(std::move(header), std::move(name)) {
    weightType_ = kWeightType;
  }

  bool PartonShowerWeightGroupInfo::isHerwigVariationName(const std::string& name) {
    std::string_view suffix(name);
    if (suffix.starts_with("Con") || suffix.starts_with("Def") || suffix.starts_with("Red"))
      suffix.remove_prefix(3);
    else
      return false;
    if (suffix.starts_with("High"))
      suffix.remove_prefix(4);
    else if (suffix.starts_with("Low"))
      suffix.remove_prefix(3);
    else
      return false;
    return suffix == "All" || suffix == "Hard" || suffix == "Secondary";
  }

  bool PartonShowerWeightGroupInfo::nameIsHerwigSyntax() const {
    return std::any_of(idsContained_.begin(), idsContained_.end(), [](const auto& weight) {
      return isHerwigVariationName(weight.label);
    });
  }

  int PartonShowerWeightGroupInfo::variationIndex(bool isISR, bool isUp, PSVarType variationType) const {
    return variationIndex(isISR, isUp, variationType, PSSplittingType::combined);
  }

  int PartonShowerWeightGroupInfo::variationIndex(bool isISR,
                                                  bool isUp,
                                                  PSVarType variationType,
                                                  PSSplittingType splittingType) const {
    // Herwig varies ISR and FSR together for All/Hard/Secondary showers.
    // Its named weights cannot be mapped to Pythia's independent ISR/FSR slots.
    if (nameIsHerwigSyntax())
      return -1;
    std::string varName = variationName(isISR, isUp, variationType, splittingType);
    int wgtIdx = weightIndexFromLabel(varName);
    // Pythia >= 8.310 uses '.' rather than ':' as the separator (e.g., isr.murfac=2.0)
    if (wgtIdx == -1 && nameIsPythiaSyntax_) {
      std::string dotName = varName;
      std::replace(dotName.begin(), dotName.end(), ':', '.');
      wgtIdx = weightIndexFromLabel(dotName);
    }
    // Guess PS idx if not in label list
    if (wgtIdx == -1 && guessPSWeightIdx_)
      wgtIdx = psWeightIdxGuess(varName);
    return wgtIdx;
  }

  std::string PartonShowerWeightGroupInfo::variationName(bool isISR,
                                                         bool isUp,
                                                         PSVarType variationType,
                                                         PSSplittingType splittingType) const {
    std::string label = isISR ? "isr" : "fsr";

    // if ((variationType == PSVarType::con || variationType == PSVarType::def ||
    // variationType == PSVarType::red) &&
    //     splittingType != PSSplittingType::combined)
    //   throw std::invalid_argument("VariationType must be muR or CNS if
    //   subprocess is specified");

    if (nameIsPythiaSyntax_) {
      // Splitting
      if (splittingType == PSSplittingType::g2gg)
        label += ":g2gg";
      else if (splittingType == PSSplittingType::g2qq)
        label += ":g2qq";
      else if (splittingType == PSSplittingType::x2xg)
        label += ":x2xg";
      else if (splittingType == PSSplittingType::q2qg)
        label += ":q2qg";
      // type
      if (variationType == PSVarType::con)
        label += isUp ? ":murfac=4.0" : ":murfac=0.25";
      else if (variationType == PSVarType::def || variationType == PSVarType::muR)
        label += isUp ? ":murfac=2.0" : ":murfac=0.5";
      else if (variationType == PSVarType::red)
        label += isUp ? ":murfac=1.414" : ":murfac=0.707";
      else if (variationType == PSVarType::cNS)
        label += isUp ? ":cns=2.0" : ":cns=-2.0";
    } else {
      // Splitting
      if (splittingType == PSSplittingType::g2gg)
        label += "_G2GG_";
      else if (splittingType == PSSplittingType::g2qq)
        label += "_G2QQ_";
      else if (splittingType == PSSplittingType::x2xg)
        label += "_X2XG_";
      else if (splittingType == PSSplittingType::q2qg)
        label += "_Q2QG_";
      // type
      if (variationType == PSVarType::con)
        label += "Con";
      else if (variationType == PSVarType::def)
        label += "Def";
      else if (variationType == PSVarType::muR)
        label += "muR";
      else if (variationType == PSVarType::red)
        label += "Red";
      else if (variationType == PSVarType::cNS)
        label += "cNS";
      // Up/Down
      if (splittingType != PSSplittingType::combined) {
        label += isUp ? "_up" : "_dn";
      } else
        label += isUp ? "Hi" : "Lo";
    }
    return label;
  }

  int PartonShowerWeightGroupInfo::psWeightIdxGuess(const std::string& varName) const {
    if (nameIsHerwigSyntax())
      return -1;
    int wgtIdx;
    if (nameIsPythiaSyntax_) {
      auto wgtIter = std::find(expectedOrderPythiaSyntax_.begin(), expectedOrderPythiaSyntax_.end(), varName);
      wgtIdx = wgtIter - expectedOrderPythiaSyntax_.begin() + 2;
    } else {
      auto wgtIter = std::find(expectedOrder_.begin(), expectedOrder_.end(), varName);
      wgtIdx = wgtIter - expectedOrder_.begin() + 2;
    }
    if (wgtIdx >= static_cast<int>(nIdsContained()))
      wgtIdx = -1;
    return wgtIdx;
  }

  void PartonShowerWeightGroupInfo::printVariables() const {
    if (nameIsHerwigSyntax()) {
      for (const auto& weight : idsContained_)
        std::cout << weight.label << " : " << weight.localIndex << "\n";
      return;
    }
    const auto& variations = (nameIsPythiaSyntax_) ? expectedOrderPythiaSyntax_ : expectedOrder_;
    for (const auto& varName : variations) {
      int wgtIdx = weightIndexFromLabel(varName);
      // Guess PS idx if not in label list
      if (wgtIdx == -1 && guessPSWeightIdx_)
        wgtIdx = psWeightIdxGuess(varName);
      if (wgtIdx != -1)
        std::cout << varName << " : " << wgtIdx << std::endl;
    }
  }

}  // namespace gen
