#ifndef SimDataFormats_GeneratorProducts_GenWeightProduct_h
#define SimDataFormats_GeneratorProducts_GenWeightProduct_h

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "FWCore/Utilities/interface/Exception.h"
#include "SimDataFormats/GeneratorProducts/interface/LesHouches.h"
#include "SimDataFormats/GeneratorProducts/interface/WeightsInfo.h"

class GenWeightInfoProduct;

typedef std::vector<std::vector<double>> WeightsContainer;

// Event weights as given by the generator, one vector per weight group (in the order of the
// GenWeightInfoProduct). centralWeight() is the reference weight of the event (XWGTUP for LHE
// weights, the nominal generator weight otherwise); normalizedWeights() gives the ratios to it.
class GenWeightProduct {
public:
  GenWeightProduct() {
    weightsVector_ = {};
    centralWeight_ = 1.;
  }
  GenWeightProduct(double w0) {
    weightsVector_ = {};
    centralWeight_ = w0;
  }
  GenWeightProduct& operator=(GenWeightProduct&& other) {
    weightsVector_ = std::move(other.weightsVector_);
    centralWeight_ = other.centralWeight_;
    return *this;
  }
  ~GenWeightProduct() {}

  void setNumWeightSets(int num) { weightsVector_.resize(num); }
  void addWeightSet() { weightsVector_.push_back({}); }
  void addWeight(double weight, int setEntry, int weightNum) {
    if (weightsVector_.empty() && setEntry == 0)
      addWeightSet();
    int maxSets = static_cast<int>(weightsVector_.size());
    if (setEntry < 0 || maxSets <= setEntry || weightNum < 0)
      throw cms::Exception("GenWeightProduct") << "Invalid weight position: WeightGroup index " << setEntry << " (max "
                                               << maxSets << "), entry " << weightNum;
    auto& weights = weightsVector_[setEntry];
    if (static_cast<int>(weights.size()) <= weightNum) {
      weights.resize(weightNum + 1);
    }
    weights[weightNum] = weight;
  }
  const WeightsContainer& weights() const { return weightsVector_; }
  // With no GEN weight groups, a second GEN weight can still accompany the nominal.
  // Preserve both in an unnamed group, which is invisible to group-based selection.
  void setGeneratorWeightsWithoutHeader(std::vector<double> weights) {
    weightsVector_.clear();
    weightsVector_.push_back(std::move(weights));
  }
  std::vector<double> generatorWeightsInInputOrder(const GenWeightInfoProduct& info) const;
  std::vector<gen::WeightsInfo> lheWeightsInHeaderOrder(const GenWeightInfoProduct& info) const;
  double centralWeight() const { return centralWeight_; }
  WeightsContainer normalizedWeights() const {
    WeightsContainer ratios = weightsVector_;
    for (auto& group : ratios)
      for (auto& weight : group)
        weight /= centralWeight_;
    return ratios;
  }

private:
  WeightsContainer weightsVector_;
  double centralWeight_;
};

#endif  // GeneratorEvent_LHEInterface_GenWeightProduct_h
