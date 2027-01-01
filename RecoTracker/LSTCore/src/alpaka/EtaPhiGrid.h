#ifndef RecoTracker_LSTCore_src_alpaka_EtaPhiGrid_h
#define RecoTracker_LSTCore_src_alpaka_EtaPhiGrid_h

#include <algorithm>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Cells at least max(`window`, kMinCellWidth) wide (phi periodic, eta clamped into the edge cells): for finite eta
  // and phi, the 3x3 neighbourhood of an object holds all its |dEta|, |dPhi| <= window partners. Count, scan, fill.
  class EtaPhiGrid {
  public:
    // Nominal |eta| span of the grid (the OT objects are within it): it only sets the number of cells, objects beyond
    // it (e.g. forward pLSs) go into the edge cells.
    static constexpr float kNominalEtaMax = 3.f;
    // Smaller windows get cells of this width, which bounds the number of cells.
    static constexpr float kMinCellWidth = 0.1f;
    // The neighbourhood of a cell: the cell and its adjacent ones, which hold all partners within one cell width.
    static constexpr int kNeighbourSpan = 3;
    static constexpr int kNeighbourCells = kNeighbourSpan * kNeighbourSpan;

    // nPhi = the largest number of cells of width >= max(window, kMinCellWidth); the eta cells have the same width.
    explicit EtaPhiGrid(float window) {
      const float minWidth = std::max(window, kMinCellWidth);
      // At least kNeighbourSpan phi cells, so that the neighbourhood visits distinct cells.
      if (!(window > 0.f && kNeighbourSpan * minWidth <= 2.f * kPi))
        lstLogicError("EtaPhiGrid: the window must be positive and leave kNeighbourSpan phi cells");
      nPhi_ = static_cast<int>(2.f * kPi / minWidth);
      const float width = 2.f * kPi / nPhi_;
      if (width < window)
        lstLogicError("EtaPhiGrid: the cell width is below the window");
      invWidth_ = 1.f / width;
      nEta_ = static_cast<int>(2.f * kNominalEtaMax * invWidth_) + 1;
      etaMin_ = -0.5f * nEta_ * width;
    }

    ALPAKA_FN_HOST_ACC unsigned int nCells() const { return static_cast<unsigned int>(nEta_ * nPhi_); }

    // Eta bin of width 1 / invWidth_, clamped into the edge bins; a NaN eta goes to the first bin.
    template <typename TAcc>
    ALPAKA_FN_ACC int etaBin(TAcc const& acc, float eta) const {
      const float bin = alpaka::math::floor(acc, (eta - etaMin_) * invWidth_);
      // alpaka min / max follow fmin / fmax: a NaN bin becomes 0, so the conversion is defined.
      return static_cast<int>(alpaka::math::min(acc, alpaka::math::max(acc, bin, 0.f), static_cast<float>(nEta_ - 1)));
    }

    // Phi bin of width 1 / invWidth_, periodic; a non-finite phi goes to the first bin.
    template <typename TAcc>
    ALPAKA_FN_ACC int phiBin(TAcc const& acc, float phi) const {
      const float bin = alpaka::math::floor(acc, (phi + kPi) * invWidth_);
      // NaN fails the comparison, which also keeps the conversion defined.
      if (!(alpaka::math::abs(acc, bin) < 2.f * nPhi_))
        return 0;
      return wrapPhiBin(static_cast<int>(bin) % nPhi_);
    }

    ALPAKA_FN_HOST_ACC int cell(int etaBin, int phiBin) const { return etaBin * nPhi_ + phiBin; }

    // Cell iNeighbour in [0, kNeighbourCells) of the neighbourhood of (etaBin, phiBin), or -1 past an eta edge.
    ALPAKA_FN_HOST_ACC int neighbourCell(int etaBin, int phiBin, int iNeighbour) const {
      constexpr int kHalfSpan = kNeighbourSpan / 2;
      const int neighbourEtaBin = etaBin + iNeighbour / kNeighbourSpan - kHalfSpan;
      if (neighbourEtaBin < 0 || neighbourEtaBin >= nEta_)
        return -1;
      return cell(neighbourEtaBin, wrapPhiBin(phiBin + iNeighbour % kNeighbourSpan - kHalfSpan));
    }

    template <typename TAcc>
    ALPAKA_FN_ACC int cell(TAcc const& acc, float eta, float phi) const {
      return cell(etaBin(acc, eta), phiBin(acc, phi));
    }

  private:
    // Phi bin index modulo nPhi_, for arguments in (-nPhi_, 2 nPhi_).
    ALPAKA_FN_HOST_ACC int wrapPhiBin(int bin) const {
      return bin < 0 ? bin + nPhi_ : (bin >= nPhi_ ? bin - nPhi_ : bin);
    }

    int nEta_;
    int nPhi_;
    float etaMin_;
    float invWidth_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
