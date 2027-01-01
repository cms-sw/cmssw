#include "catch2/catch_all.hpp"

#include "GeneratorInterface/Core/interface/GenWeightHelper.h"

#include <string>
#include <vector>

namespace {
  // Weight names written by Pythia to the GenLumiInfoHeader, with the given separator
  // (':' up to Pythia 8.30x, '.' from 8.310)
  std::vector<std::string> pythiaNames(const std::string& sep) {
    std::vector<std::string> names = {"nominal", "Baseline"};
    for (const std::string sr : {"fsr", "isr"}) {
      for (const std::string var :
           {"murfac=0.707", "murfac=1.414", "murfac=0.5", "murfac=2.0", "murfac=0.25", "murfac=4.0"})
        names.push_back(sr + sep + var);
      for (const std::string var : {"murfac=0.5", "murfac=2.0"})
        for (const std::string split : {"g2gg", "g2qq", "q2qg", "x2xg"})
          names.push_back(sr + sep + split + sep + var);
      for (const std::string var : {"cns=-2.0", "cns=2.0"})
        for (const std::string split : {"g2gg", "g2qq", "q2qg", "x2xg"})
          names.push_back(sr + sep + split + sep + var);
    }
    return names;
  }

  void checkPythiaPS(const std::vector<std::string>& names) {
    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames(names, false);
    REQUIRE(groups.size() == 1);
    REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kPartonShowerWeights);
    REQUIRE(gen::weightGroupBase(groups[0]).nIdsContained() == names.size());
    REQUIRE(gen::weightGroupBase(groups[0]).isWellFormed());
    const auto& ps = std::get<gen::PartonShowerWeightGroupInfo>(groups[0]);
    REQUIRE(ps.nameIsPythiaSyntax());
    auto nameAt = [&names](int idx) { return idx < 0 ? std::string("missing") : names.at(idx); };
    REQUIRE(nameAt(ps.weightIndexFromLabel("Baseline")) == "Baseline");
    const char sep = names[2][3];
    REQUIRE(nameAt(ps.isrCombinedUpIndex(gen::PSVarType::def)) == std::string("isr") + sep + "murfac=2.0");
    REQUIRE(nameAt(ps.isrCombinedDownIndex(gen::PSVarType::def)) == std::string("isr") + sep + "murfac=0.5");
    REQUIRE(nameAt(ps.fsrCombinedUpIndex(gen::PSVarType::def)) == std::string("fsr") + sep + "murfac=2.0");
    REQUIRE(nameAt(ps.fsrCombinedDownIndex(gen::PSVarType::def)) == std::string("fsr") + sep + "murfac=0.5");
  }

  // Two groups of two LHE weights each, with the given IDs for the header indices 0-3
  GenWeightInfoProduct lheWeightInfo(const std::vector<std::string>& ids) {
    gen::WeightGroupInfoContainer groups;
    for (int g = 0; g < 2; g++) {
      gen::UnknownWeightGroupInfo group("group" + std::to_string(g));
      for (int k = 0; k < 2; k++)
        group.addContainedId(2 * g + k, ids.at(2 * g + k), "");
      groups.push_back(group);
    }
    return GenWeightInfoProduct(groups);
  }
}  // namespace

TEST_CASE("WeightHelper placement of LHE event weights", "[WeightHelper]") {
  gen::GenWeightHelper helper;
  const WeightsContainer expected = {{1., 2.}, {3., 4.}};

  SECTION("Weights in header order") {
    auto info = lheWeightInfo({"1001", "1002", "2001", "2002"});
    std::vector<gen::WeightsInfo> weights = {{"1001", 1.}, {"1002", 2.}, {"2001", 3.}, {"2002", 4.}};
    REQUIRE(helper.weightProduct(info, weights, 1.)->weights() == expected);
  }

  SECTION("Weights are stored as given, with the central weight for the ratios") {
    auto info = lheWeightInfo({"1001", "1002", "2001", "2002"});
    std::vector<gen::WeightsInfo> weights = {{"1001", 1.}, {"1002", 2.}, {"2001", 3.}, {"2002", 4.}};
    auto product = helper.weightProduct(info, weights, 2.);
    REQUIRE(product->weights() == expected);
    REQUIRE(product->centralWeight() == 2.);
    REQUIRE(product->normalizedWeights() == WeightsContainer{{0.5, 1.}, {1.5, 2.}});
  }

  SECTION("Weights out of header order are placed by their ID") {
    auto info = lheWeightInfo({"1001", "1002", "2001", "2002"});
    std::vector<gen::WeightsInfo> weights = {{"2002", 4.}, {"1001", 1.}, {"2001", 3.}, {"1002", 2.}};
    auto product = helper.weightProduct(info, weights, 1.);
    REQUIRE(product->weights() == expected);
    auto restored = product->lheWeightsInHeaderOrder(info);
    REQUIRE(restored.size() == weights.size());
    REQUIRE(restored[0].id == "1001");
    REQUIRE(restored[0].wgt == 1.);
    REQUIRE(restored[3].id == "2002");
    REQUIRE(restored[3].wgt == 4.);
  }

  SECTION("IDs that equal the index of another weight (workflow 562)") {
    auto info = lheWeightInfo({"1", "2", "3", "4"});
    std::vector<gen::WeightsInfo> weights = {{"1", 1.}, {"2", 2.}, {"3", 3.}, {"4", 4.}};
    REQUIRE(helper.weightProduct(info, weights, 1.)->weights() == expected);
  }

  SECTION("A weight ID that is not in the header throws without an unassociated group") {
    auto info = lheWeightInfo({"1001", "1002", "2001", "2002"});
    std::vector<gen::WeightsInfo> weights = {{"1001", 1.}, {"9999", 2.}, {"2001", 3.}, {"2002", 4.}};
    REQUIRE_THROWS_AS(helper.weightProduct(info, weights, 1.), cms::Exception);
  }
}

TEST_CASE("GEN weights without a generator weight header", "[WeightHelper]") {
  gen::GenWeightHelper helper;
  const GenWeightInfoProduct info;
  const std::vector<double> original{-2., 0.5};
  auto product = helper.weightProduct(info, original, original.front());
  REQUIRE(product->centralWeight() == -2.);
  REQUIRE(product->generatorWeightsInInputOrder(info) == original);
}

TEST_CASE("GenWeightHelper parsing of generator weight names", "[GenWeightHelper]") {
  SECTION("Pythia PS weights, ':' separator") { checkPythiaPS(pythiaNames(":")); }

  SECTION("Pythia PS weights, '.' separator (Pythia >= 8.310)") { checkPythiaPS(pythiaNames(".")); }

  SECTION("Sherpa weights") {
    std::vector<std::string> names = {"Weight", "MEWeight", "WeightNormalisation", "NTrials"};
    for (const std::string mur : {"0.5", "1", "2"})
      for (const std::string muf : {"0.5", "1", "2"})
        if (!(mur == "1" && muf == "1"))
          names.push_back("MUR" + mur + "_MUF" + muf + "_PDF303200");
    names.push_back("MUR1_MUF1_PDF303200");
    for (int i = 1; i <= 100; i++)
      names.push_back("MUR1_MUF1_PDF" + std::to_string(303200 + i));
    names.push_back("MUR1_MUF1_PDF13000");
    names.push_back("MUR2_MUF2_PDF13000");

    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames(names, false);
    REQUIRE(groups.size() == 4);

    REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kUnknownWeights);
    REQUIRE(gen::weightGroupBase(groups[0]).nIdsContained() == 4);

    REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kScaleWeights);
    const auto& scale = std::get<gen::ScaleWeightGroupInfo>(groups[1]);
    REQUIRE(scale.nIdsContained() == 9);
    REQUIRE(scale.isWellFormed());
    REQUIRE(scale.lhaid() == 303200);
    REQUIRE(scale.centralIndex() == 8);
    REQUIRE(scale.muR2muF1Index() == 6);

    REQUIRE(gen::weightGroupBase(groups[2]).weightType() == gen::WeightType::kPdfWeights);
    const auto& pdf = std::get<gen::PdfWeightGroupInfo>(groups[2]);
    REQUIRE(pdf.nIdsContained() == 100);
    REQUIRE(pdf.parentLhapdfId() == 303200);
    // The first weight of the group is the 13th in the event (after 4 Sherpa and 9 scale weights)
    REQUIRE(pdf.weightMetaInfo(0).globalIndex == 13);

    // Scale variations with an alternative PDF
    REQUIRE(gen::weightGroupBase(groups[3]).weightType() == gen::WeightType::kScaleWeights);
    REQUIRE(gen::weightGroupBase(groups[3]).nIdsContained() == 2);
  }

  SECTION("Unrecognized weight names") {
    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames({"central", "foo", "bar"}, true);
    REQUIRE(groups.size() == 2);
    REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kUnknownWeights);
    REQUIRE(gen::weightGroupBase(groups[0]).nIdsContained() == 3);
    REQUIRE(gen::weightGroupBase(groups[1]).name() == "unassociated");
  }
}

TEST_CASE("PDF uncertainty types and descriptions come from LHAPDF", "[GenWeightHelper][PDF]") {
  struct PdfCase {
    int lhaid;
    const char* errorType;
    gen::PdfUncertaintyType uncertaintyType;
    const char* descriptionPrefix;
  };
  for (const auto& test : {PdfCase{325300, "symmhessian+as", gen::kHessianUnc, "Hessian "},
                           PdfCase{316200, "replicas", gen::kMonteCarloUnc, "Monte Carlo "},
                           PdfCase{14000, "hessian", gen::kHessianUnc, "Hessian "}}) {
    INFO("LHAPDF ID " << test.lhaid);
    const auto name = LHAPDF::lookupPDF(test.lhaid).first;
    REQUIRE(LHAPDF::PDFSet(name).errorType() == test.errorType);

    gen::PdfWeightGroupInfo directGroup(name);
    const auto size = LHAPDF::PDFSet(name).size();
    REQUIRE_FALSE(directGroup.isIdInParentSet(test.lhaid));
    directGroup.setParentLhapdfInfo(test.lhaid, size, test.errorType);
    REQUIRE_FALSE(directGroup.isIdInParentSet(test.lhaid - 1));
    REQUIRE(directGroup.isIdInParentSet(test.lhaid));
    REQUIRE(directGroup.isIdInParentSet(test.lhaid + size - 1));
    REQUIRE_FALSE(directGroup.isIdInParentSet(test.lhaid + size));
    REQUIRE(directGroup.uncertaintyType() == test.uncertaintyType);

    gen::GenWeightHelper helper;
    const auto groups = helper.parseWeightGroupsFromNames(
        {"nominal", "LHE, id = 1001, group = " + name + ", PDF=" + std::to_string(test.lhaid) + " MemberID=0"}, false);
    REQUIRE(groups.size() == 2);
    REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kPdfWeights);
    const auto& pdf = std::get<gen::PdfWeightGroupInfo>(groups[1]);
    REQUIRE(pdf.parentLhapdfId() == test.lhaid);
    REQUIRE(pdf.uncertaintyType() == test.uncertaintyType);
    REQUIRE(pdf.description() == std::string(test.descriptionPrefix) + "Uncertainty sets for LHAPDF set " + name +
                                     " with LHAID = " + std::to_string(test.lhaid) + "; ");
  }

  SECTION("Missing error type remains unknown, including after changing parent set") {
    gen::PdfWeightGroupInfo group;
    group.setParentLhapdfInfo(325300, 1, "symmhessian+as");
    REQUIRE(group.uncertaintyType() == gen::kHessianUnc);
    // cteq6l1 does not define ErrorType in its LHAPDF metadata.
    REQUIRE(LHAPDF::PDFSet("cteq6l1").errorType() == "unknown");
    group.setParentLhapdfInfo(10042, 1, "unknown");
    REQUIRE(group.uncertaintyType() == gen::kUnknownUnc);
  }
}

TEST_CASE("Sherpa associated EW corrections are matrix-element variations", "[GenWeightHelper][SherpaEW]") {
  const std::vector<std::string> corrections = {"ASSEW",
                                                "MULTIASSEW",
                                                "EXPASSEW",
                                                "ASSEWLO1",
                                                "MULTIASSEWLO1",
                                                "EXPASSEWLO1",
                                                "ASSEWLO1LO2",
                                                "MULTIASSEWLO1LO2",
                                                "EXPASSEWLO1LO2",
                                                "ASSEWLO1LO2LO3",
                                                "MULTIASSEWLO1LO2LO3",
                                                "EXPASSEWLO1LO2LO3"};

  SECTION("Preserve all twelve EW labels alongside ordinary Sherpa groups") {
    std::vector<std::string> names = {"Weight", "MEWeight", "WeightNormalisation", "NTrials"};
    for (const std::string mur : {"0.5", "1", "2"})
      for (const std::string muf : {"0.5", "1", "2"})
        names.push_back("MUR" + mur + "_MUF" + muf + "_PDF261000");
    for (int i = 1; i <= 100; ++i)
      names.push_back("MUR1_MUF1_PDF" + std::to_string(261000 + i));
    const size_t firstEW = names.size();
    for (const auto& correction : corrections)
      names.push_back("MUR1_MUF1_PDF261000_" + correction);
    names.push_back("unrecognized");

    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames(names, false);
    REQUIRE(groups.size() == 5);
    REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kUnknownWeights);
    REQUIRE(gen::weightGroupBase(groups[0]).nIdsContained() == 4);
    REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kScaleWeights);
    REQUIRE(gen::weightGroupBase(groups[1]).nIdsContained() == 9);
    REQUIRE(gen::weightGroupBase(groups[1]).isWellFormed());
    REQUIRE(gen::weightGroupBase(groups[2]).weightType() == gen::WeightType::kPdfWeights);
    REQUIRE(gen::weightGroupBase(groups[2]).nIdsContained() == 100);
    REQUIRE(gen::weightGroupBase(groups[3]).weightType() == gen::WeightType::kMEParamWeights);
    REQUIRE(gen::weightGroupBase(groups[3]).nIdsContained() == corrections.size());
    REQUIRE(gen::weightGroupBase(groups[3]).isWellFormed());
    REQUIRE(gen::weightGroupBase(groups[3]).description().find("associated EW") != std::string::npos);
    for (size_t i = 0; i < corrections.size(); ++i) {
      const auto& meta = gen::weightGroupBase(groups[3]).weightMetaInfo(i);
      REQUIRE(meta.globalIndex == firstEW + i);
      REQUIRE(meta.localIndex == i);
      REQUIRE(meta.label == names[firstEW + i]);
      REQUIRE(gen::weightGroupBase(groups[3]).description().find("[" + std::to_string(i) + "] " + meta.label) !=
              std::string::npos);
    }
    REQUIRE(gen::weightGroupBase(groups[4]).weightType() == gen::WeightType::kUnknownWeights);
    REQUIRE(gen::weightGroupBase(groups[4]).nIdsContained() == 1);
  }

  SECTION("EW suffix takes precedence over scale and PDF tokens") {
    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames({"nominal", "MUR2_MUF0.5_PDF261001_MULTIASSEW"}, false);
    REQUIRE(groups.size() == 2);
    REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kMEParamWeights);
    REQUIRE(gen::weightGroupBase(groups[1]).isWellFormed());
  }

  SECTION("Unrecognized Sherpa suffixes stay unknown") {
    gen::GenWeightHelper helper;
    auto groups = helper.parseWeightGroupsFromNames(
        {"nominal", "MUR1_MUF1_PDF261000_NOTEW", "MUR1_MUF1_PDF261000_ASSEWLO2"}, false);
    REQUIRE(groups.size() == 2);
    REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kUnknownWeights);
    REQUIRE(gen::weightGroupBase(groups[1]).nIdsContained() == 2);
  }
}

TEST_CASE("Embedded LHE PDF splitting preserves a returning shower group", "[GenWeightHelper][PythiaPS]") {
  const auto separator = GENERATE(std::string(":"), std::string("."));
  const auto splitPdf = GENERATE(false, true);
  INFO("separator=" << separator << ", splitPdf=" << splitPdf);
  const auto showerNames = pythiaNames(separator);
  std::vector<std::string> names = {"nominal", "LHE, id = 1001, group = PDF_variation, PDF=261000 MemberID=0"};
  if (splitPdf)
    names.push_back("LHE, id = 1002, group = PDF_variation, PDF=303200 MemberID=0");
  const auto firstShower = names.size();
  names.insert(names.end(), showerNames.begin() + 1, showerNames.end());
  names.push_back("unrecognized");

  gen::GenWeightHelper helper;
  auto groups = helper.parseWeightGroupsFromNames(names, false);
  REQUIRE(groups.size() == (splitPdf ? 4 : 3));
  REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kPartonShowerWeights);
  const auto& ps = std::get<gen::PartonShowerWeightGroupInfo>(groups[0]);
  REQUIRE(ps.nIdsContained() == showerNames.size());
  REQUIRE(ps.isWellFormed());
  REQUIRE(ps.nameIsPythiaSyntax());
  for (size_t i = 0; i < showerNames.size(); ++i) {
    const auto& meta = ps.weightMetaInfo(i);
    REQUIRE(meta.localIndex == i);
    REQUIRE(meta.globalIndex == (i == 0 ? 0 : firstShower + i - 1));
    REQUIRE(meta.label == showerNames[i]);
  }
  REQUIRE(ps.weightMetaInfo(ps.isrCombinedUpIndex(gen::PSVarType::def)).label == "isr" + separator + "murfac=2.0");
  REQUIRE(ps.weightMetaInfo(ps.fsrCombinedDownIndex(gen::PSVarType::def)).label == "fsr" + separator + "murfac=0.5");
  for (size_t i = 1; i + 1 < groups.size(); ++i) {
    REQUIRE(gen::weightGroupBase(groups[i]).weightType() == gen::WeightType::kPdfWeights);
    REQUIRE(gen::weightGroupBase(groups[i]).nIdsContained() == 1);
  }
  REQUIRE(gen::weightGroupBase(groups.back()).weightType() == gen::WeightType::kUnknownWeights);
  REQUIRE(gen::weightGroupBase(groups.back()).nIdsContained() == 1);
  REQUIRE(gen::weightGroupBase(groups.back()).weightMetaInfo(0).globalIndex == names.size() - 1);
}

TEST_CASE("MadGraph PDF set and member labels resolve individual LHAPDF IDs", "[GenWeightHelper][PDFMember]") {
  struct Helper : gen::WeightHelper {
    using gen::WeightHelper::lhapdfId;
  };
  Helper helper;
  gen::PdfWeightGroupInfo pdf;
  SECTION("Text set IDs include the member number") {
    for (int member : {0, 1, 102}) {
      gen::ParsedWeight weight{"", 0, "PDF_variation", "PDF=325300 MemberID=" + std::to_string(member), {}, 0};
      REQUIRE(helper.lhapdfId(weight, pdf) == 325300 + member);
    }
    gen::ParsedWeight weight{"", 0, "PDF_variation", "lhapdf=325301", {}, 0};
    REQUIRE(helper.lhapdfId(weight, pdf) == 325301);
  }
  SECTION("An expanded XML PDF attribute takes precedence over the text") {
    gen::ParsedWeight weight{"", 0, "PDF_variation", "PDF=325300 MemberID=1", {{"PDF", "325301"}}, 0};
    REQUIRE(helper.lhapdfId(weight, pdf) == 325301);
    weight.attributes["PDF"] = "325302";
    REQUIRE(helper.lhapdfId(weight, pdf) == 325302);
  }
  SECTION("Invalid members cannot spill into another PDF set") {
    for (int member : {-1, 103}) {
      gen::ParsedWeight weight{"", 0, "PDF_variation", "PDF=325300 MemberID=" + std::to_string(member), {}, 0};
      REQUIRE_THROWS(helper.lhapdfId(weight, pdf));
    }
  }
  SECTION("Complete sets retain their member order across PDF splits and returning PS weights") {
    const auto shower = pythiaNames(".");
    std::vector<std::string> names{"nominal"};
    for (const auto& entry : {std::pair<int, int>{325300, 103}, {14000, 59}})
      for (int member = 0; member < entry.second; ++member)
        names.push_back("LHE, id = " + std::to_string(names.size()) + ", group = PDF_variation, PDF=" +
                        std::to_string(entry.first) + " MemberID=" + std::to_string(member));
    names.insert(names.end(), shower.begin() + 1, shower.end());
    gen::GenWeightHelper parser;
    const auto groups = parser.parseWeightGroupsFromNames(names, false);
    REQUIRE(groups.size() == 3);
    REQUIRE(gen::weightGroupBase(groups[0]).nIdsContained() == 46);
    REQUIRE(gen::weightGroupBase(groups[0]).isWellFormed());
    for (size_t i = 1; i < groups.size(); ++i) {
      auto& group = std::get<gen::PdfWeightGroupInfo>(groups[i]);
      const int base = i == 1 ? 325300 : 14000;
      const size_t count = i == 1 ? 103 : 59;
      REQUIRE(group.parentLhapdfId() == base);
      REQUIRE(group.nIdsContained() == count);
      REQUIRE(group.isWellFormed());
      for (size_t member = 0; member < count; ++member) {
        REQUIRE(group.lhaIds()[member] == base + static_cast<int>(member));
        REQUIRE(group.weightMetaInfo(member).localIndex == member);
      }
    }
  }
}

TEST_CASE("Flattened MadGraph scales reconstruct the default and dynamical nine-point grids",
          "[GenWeightHelper][EmbeddedScales]") {
  const std::vector<std::pair<float, float>> factors = {
      {1, 1}, {2, 1}, {0.5, 1}, {1, 2}, {2, 2}, {0.5, 2}, {1, 0.5}, {2, 0.5}, {0.5, 0.5}};
  const std::vector<std::string> dynamicNames = {"sum pt", "HT", "HT/2", "sqrts"};
  std::vector<std::string> names{"nominal"};
  for (const auto& factor : factors) {
    std::string label;
    if (factor.first != 1)
      label += " MUR=" + std::to_string(factor.first);
    if (factor.second != 1)
      label += " MUF=" + std::to_string(factor.second);
    for (size_t choice = 0; choice <= dynamicNames.size(); ++choice) {
      const auto dynamic = choice == 0 ? "" : " dyn_scale_choice=" + dynamicNames[choice - 1];
      names.push_back("LHE, id = " + std::to_string(1000 + names.size()) + ", group = Central scale variation, " +
                      label + dynamic);
    }
  }
  gen::GenWeightHelper parser;
  const auto groups = parser.parseWeightGroupsFromNames(names, false);
  REQUIRE(groups.size() == 2);
  REQUIRE(gen::weightGroupBase(groups[1]).weightType() == gen::WeightType::kScaleWeights);
  const auto& scale = std::get<gen::ScaleWeightGroupInfo>(groups[1]);
  REQUIRE(scale.nIdsContained() == 45);
  REQUIRE(scale.isWellFormed());
  const std::vector<size_t> expected{40, 10, 25, 30, 0, 15, 35, 5, 20};
  REQUIRE(scale.muIndices() == expected);
  REQUIRE(scale.centralIndex() == 0);
  REQUIRE(scale.dynNames() == dynamicNames);
  for (size_t i = 0; i < factors.size(); ++i) {
    REQUIRE(scale.scaleIndex(factors[i].first, factors[i].second) == 5 * i);
    for (size_t choice = 0; choice < dynamicNames.size(); ++choice)
      REQUIRE(scale.scaleIndex(factors[i].first, factors[i].second, dynamicNames[choice]) == 5 * i + choice + 1);
  }
  SECTION("Explicitly malformed factors remain invalid") {
    names.push_back("LHE, id = 1100, group = Central scale variation, MUR=bad MUF=1");
    const auto bad = parser.parseWeightGroupsFromNames(names, false);
    REQUIRE_FALSE(gen::weightGroupBase(bad[1]).isWellFormed());
  }
}

TEST_CASE("Shower groups retain the producing helper's index policy", "[GenWeightHelper]") {
  const std::vector<std::string> names{
      "nominal", "baseline", "fsrRedLo", "fsrRedHi", "isrConHi", "isrConLo", "fsrConHi"};
  gen::GenWeightHelper guessing, strict;
  guessing.setGuessPSWeightIdx(true);
  strict.setGuessPSWeightIdx(false);
  const auto withGuess = guessing.parseWeightGroupsFromNames(names, false);
  const auto withoutGuess = strict.parseWeightGroupsFromNames(names, false);
  REQUIRE(std::get<gen::PartonShowerWeightGroupInfo>(withGuess.at(0)).isrCombinedUpIndex(gen::PSVarType::def) == 6);
  REQUIRE(std::get<gen::PartonShowerWeightGroupInfo>(withoutGuess.at(0)).isrCombinedUpIndex(gen::PSVarType::def) == -1);
}

TEST_CASE("Herwig shower names are grouped without assuming Pythia ISR/FSR slots", "[GenWeightHelper][Herwig]") {
  std::vector<std::string> names{"nominal"};
  for (const std::string scale : {"Con", "Def", "Red"})
    for (const std::string direction : {"High", "Low"})
      for (const std::string shower : {"All", "Hard", "Secondary"})
        names.push_back(scale + direction + shower);
  gen::GenWeightHelper helper;
  helper.setGuessPSWeightIdx(true);
  auto groups = helper.parseWeightGroupsFromNames(names, false);
  REQUIRE(groups.size() == 1);
  REQUIRE(gen::weightGroupBase(groups[0]).weightType() == gen::WeightType::kPartonShowerWeights);
  REQUIRE(gen::weightGroupBase(groups[0]).isWellFormed());
  const auto& ps = std::get<gen::PartonShowerWeightGroupInfo>(groups[0]);
  REQUIRE(ps.nameIsHerwigSyntax());
  REQUIRE_FALSE(ps.nameIsPythiaSyntax());
  REQUIRE(ps.nIdsContained() == 19);
  for (size_t i = 0; i < names.size(); ++i) {
    REQUIRE(ps.weightMetaInfo(i).label == names[i]);
    REQUIRE(ps.weightMetaInfo(i).globalIndex == i);
    REQUIRE(ps.weightIndexFromLabel(names[i]) == static_cast<int>(i));
  }
  const auto index = ps.isrCombinedUpIndex(gen::PSVarType::def);
  const auto guessed = ps.psWeightIdxGuess("isrDefHi");
  REQUIRE(index == -1);
  REQUIRE(guessed == -1);

  // A configured subset is valid too; similar arbitrary labels stay unknown.
  auto subset = helper.parseWeightGroupsFromNames({"nominal", "DefHighAll", "DefLowAll"}, false);
  REQUIRE(subset.size() == 1);
  REQUIRE(gen::weightGroupBase(subset[0]).isWellFormed());
  for (const std::string name : {"ConHighAllExtra", "DefLowPrimary", "RedHigh", "conhighall"}) {
    CAPTURE(name);
    REQUIRE_FALSE(gen::PartonShowerWeightGroupInfo::isHerwigVariationName(name));
    auto other = helper.parseWeightGroupsFromNames({"nominal", name}, false);
    REQUIRE(other.size() == 2);
    REQUIRE(gen::weightGroupBase(other[1]).weightType() == gen::WeightType::kUnknownWeights);
  }
}
