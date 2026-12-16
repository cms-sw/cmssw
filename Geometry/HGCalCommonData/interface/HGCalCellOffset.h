#ifndef Geometry_HGCalCommonData_HGCalCellOffset_h
#define Geometry_HGCalCommonData_HGCalCellOffset_h

#include <cmath>
#include <cstdint>
#include <array>
#include <vector>
#include <memory>
#include "Geometry/HGCalCommonData/interface/HGCalCell.h"

class HGCalCellOffset {
public:
  HGCalCellOffset(double waferSize,
                  int32_t nFine,
                  int32_t nCoarse,
                  double guardRingOffset_,
                  double mouseBiteCut_,
                  double sizeOffset_);

  std::pair<double, double> cellOffsetUV2XY1(int32_t u, int32_t v, int32_t placementIndex, int32_t type);
  std::pair<double, double> cellOffsetUV2XY1(
      int32_t u, int32_t v, int32_t placementIndex, int32_t type, int32_t partialType);
  std::vector<std::pair<double, double>> cellCorners(int32_t u, int32_t v, int32_t placementIndex, int32_t type);
  double cellAreaUV(int32_t u, int32_t v, int32_t placementIndex, int32_t type, bool reco);
  double cellAreaUV(int32_t u, int32_t v, int32_t placementIndex, int32_t type, int32_t partialType, bool reco);

private:
  const double sqrt3_ = std::sqrt(3.0);
  const double sqrt3By2_ = (0.5 * sqrt3_);
  std::array<std::array<std::array<double, 6>, 6>, 2> offsetX, offsetY;
  std::array<std::array<std::array<double, 6>, 25>, 2> offsetPartialX, offsetPartialY;
  int32_t ncell_[2];
  double cellX_[2], cellY_[2], fullArea[2], cellArea[2][6], cellAreaPartial[2][25];
  std::unique_ptr<HGCalCell> hgcalcell_;
  const int map_idx[6] = {1, 0, 2, 4, 3, 5};
  const int sx[6] = {-1, -1, 1, -1, -1, 1};
  const int sy[6] = {1, 1, -1, 1, 1, -1};
  bool reco;
  using RefCorners = std::array<std::array<std::vector<double>, 6>, 2>;
  using Corners = std::array<std::array<std::array<std::vector<double>, 6>, 6>, 2>;
  Corners cornerX, cornerY;

  static inline const RefCorners refCornerX_ = {{// k = 0 : HD (fine)
                                                 {{
                                                     {},                                           // fullCell
                                                     {4.028, 0.000, -2.223, 4.028},                // cornerCell
                                                     {-0.992, 2.326, 4.651, 2.326, -0.992},        // truncatedCell
                                                     {2.326, -2.326, -4.651, -1.830, 5.147},       // extendedCell
                                                     {-2.873, 0.000, 4.028, 4.028, 1.805, 0.504},  // truncatedMBCell
                                                     {4.028, 0.000, -4.028, -4.028, 1.301, 4.028}  // extendedMBCell
                                                 }},
                                                 // k = 1 : LD (coarse)
                                                 {{
                                                     {},                                            // fullCell
                                                     {6.042, 0.000, -4.887, -3.524, 6.042},         // cornerCell
                                                     {-2.155, 3.488, 6.977, 3.488, -2.155},         // truncatedCell
                                                     {3.488, -3.488, -6.977, -2.411, 8.054},        // extendedCell
                                                     {},                                            // truncatedMBCell
                                                     {6.042, 0.000, -6.042, -6.042, -2.727, 6.042}  // extendedMBCell
                                                 }}}};

  static inline const RefCorners refCornerY_ = {{// k = 0 : HD (fine)
                                                 {{{},
                                                   {2.325, 4.651, 3.368, -0.241},
                                                   {-4.028, -4.028, 0.000, 4.028, 4.028},
                                                   {4.028, 4.028, 0.000, -4.887, -0.859},
                                                   {2.992, 4.651, 2.326, -2.325, -3.609, -2.858},
                                                   {2.325, 4.651, 2.325, -0.241, -3.318, -3.317}}},
                                                 // k = 1 : LD (coarse)
                                                 {{{},
                                                   {3.489, 6.977, 4.155, 1.794, -3.729},
                                                   {-6.042, -6.042, 0.000, 6.042, 6.042},
                                                   {6.042, 6.042, 0.000, -7.908, -1.866},
                                                   {},
                                                   {3.489, 6.977, 3.488, -3.730, -5.644, -5.643}}}}};
};

#endif
