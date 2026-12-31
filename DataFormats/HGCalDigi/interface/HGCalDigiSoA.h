#ifndef DataFormats_HGCalDigi_interface_HGCalDigiSoA_h
#define DataFormats_HGCalDigi_interface_HGCalDigiSoA_h

#include <cstdint>  // for uint8_t

#include <Eigen/Core>

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace hgcaldigi {

  using VecCM = Eigen::Matrix<double, 24, 1>;
  using MatCM = Eigen::Matrix<double, 24, 24>;

  // Generate structure of arrays (SoA) layout with Digi dataformat
  GENERATE_SOA_LAYOUT(HGCalDigiSoALayout,
                      SOA_COLUMN(uint8_t, tctp),
                      SOA_COLUMN(uint16_t, adcm1),
                      SOA_COLUMN(uint16_t, adc),
                      SOA_COLUMN(uint16_t, tot),
                      SOA_COLUMN(uint16_t, toa),
                      SOA_COLUMN(uint16_t, flags))
  using HGCalDigiSoA = HGCalDigiSoALayout<>;

  // pedestal accumulators (need to do on per channel)
  GENERATE_SOA_LAYOUT(HGCalPedestalAccumulatorsSoALayout,
                      SOA_COLUMN(double, N),       //channel normalization
                      SOA_COLUMN(double, A),       //ADC sum
                      SOA_COLUMN(double, AA),      //ADC x ADC sum
                      SOA_EIGEN_COLUMN(VecCM, AC)  //ADC x CM sum
  )
  using HGCalPedestalAccumulatorsSoA = HGCalPedestalAccumulatorsSoALayout<>;

  // CM accumulators (only need to do once per module)
  GENERATE_SOA_LAYOUT(HGCalCMAccumulatorsSoALayout,
                      SOA_COLUMN(double, N),       //channel normalization
                      SOA_EIGEN_COLUMN(VecCM, C),  //CM sum
                      SOA_EIGEN_COLUMN(MatCM, CC)  //CM x CM sum
  )
  using HGCalCMAccumulatorsSoA = HGCalCMAccumulatorsSoALayout<>;

  // pedestal
  GENERATE_SOA_LAYOUT(HGCalPedestalsSoALayout,
                      SOA_COLUMN(double, p),         //pedestal
                      SOA_COLUMN(double, n),         //noise
                      SOA_EIGEN_COLUMN(VecCM, beta)  //pearson coefficient with respect to each CM channel
  )
  using HGCalPedestalsSoA = HGCalPedestalsSoALayout<>;

  // CM pedestals
  GENERATE_SOA_LAYOUT(HGCalCMPedestalsSoALayout,
                      SOA_EIGEN_COLUMN(VecCM, p),   //pedestal
                      SOA_EIGEN_COLUMN(VecCM, n),   //noise
                      SOA_EIGEN_COLUMN(MatCM, cov)  //covariance matrix
  )
  using HGCalCMPedestalsSoA = HGCalCMPedestalsSoALayout<>;

}  // namespace hgcaldigi

#endif  // DataFormats_HGCalDigi_interface_HGCalDigiSoA_h
