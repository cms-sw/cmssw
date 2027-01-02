#ifndef RecoLocalCalo_HGCalRecAlgos_interface_HGCalPedestalAccumulatorHostAlgorithms_h
#define RecoLocalCalo_HGCalRecAlgos_interface_HGCalPedestalAccumulatorHostAlgorithms_h

#include <Eigen/Cholesky>

#include "CondFormats/HGCalObjects/interface/HGCalMappingParameterHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalDigiHost.h"

namespace hgcaldigi {

  //these types are used to build selected subsets of the matrices. Although these could work on the device with CUDA they don't seem to be possible to compile with ROCm
  //due to an  undefined hidden `symbol: Eigen::internal::manage_caching_sizes(Eigen::Action, long*, long*, long*)`
  //so for now these are run on the host
  using SelectedCov = Eigen::
      Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, VecCM::SizeAtCompileTime, VecCM::SizeAtCompileTime>;
  using SelectedVec = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, VecCM::SizeAtCompileTime, 1>;

  /**
   @short pedestal regression amkes use of the accumulated pedestals to regress the coefficients  $A-P = \sum_i \beta_i (CM_i-PCM_i)$
   a first pass on the CM channels is performed to remove from the regression channels with noise <=0 or with a negative covariance with respect to the channel
   the remaining "good" channels are used in the regression
   Given the symmetry of the covariance matrix, a Cholesky type of decomposition (LDL) is used to invert the matrix and find the coefficients
   Unfortunately this type of algorithm is not available on the device side hence which is another reason why this method is currently implemented on the host side only
   */
  inline void regressPedestals(HGCalPedestalAccumulatorsHost const& accumulators,
                               HGCalPedestalsHost& pedestals,
                               HGCalCMPedestalsHost const& cmPedestals,
                               hgcal::HGCalDenseIndexInfoHost const& index) {
    for (Eigen::Index channel = 0; channel < accumulators.view().metadata().size(); ++channel) {
      auto const accumulator = accumulators.view()[channel];
      auto pedestal = pedestals.view()[channel];
      pedestal.beta() = VecCM::Zero();

      //filter out stuck channels or those that didn't accumulate anything
      if (pedestal.n() <= 0. || accumulator.N() <= 0.)
        continue;

      //filter out CM channels that are stuck or show a negative covariance with the channel
      auto const moduleIndex = index.view()[channel].modInfoIdx();
      auto const cmPedestal = cmPedestals.view()[moduleIndex];
      const VecCM pcmCov =
          accumulator.AC() / accumulator.N() - VecCM::Constant(pedestal.p()).cwiseProduct(cmPedestal.p());

      Eigen::Index good[VecCM::SizeAtCompileTime];
      Eigen::Index ngood = 0;
      for (Eigen::Index cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
        if (cmPedestal.n()(cmIndex) <= 0. || pcmCov(cmIndex) <= 0.)
          continue;
        good[ngood++] = cmIndex;
      }

      if (ngood == 0)
        continue;

      //build the matrix / vector subset of selected channels to solve `subCov * beta = rhs`
      SelectedCov subCov(ngood, ngood);
      SelectedVec rhs(ngood);
      for (Eigen::Index a = 0; a < ngood; ++a) {
        const Eigen::Index idx_a = good[a];
        rhs(a) = pcmCov(idx_a);
        for (Eigen::Index b = 0; b < ngood; ++b) {
          const Eigen::Index idx_b = good[b];
          subCov(a, b) = cmPedestal.cov()(idx_a, idx_b);
        }
      }

      //a single good channel is better than none and easy to solve: let's hope it never happens in the detector
      if (ngood == 1) {
        if (subCov(0, 0) > 0.)
          pedestal.beta()(good[0]) = rhs(0) / subCov(0, 0);
        continue;
      }

      //apply Cholesky (LDL) decomposition and solve for the coefficients
      Eigen::LDLT<SelectedCov> decomposition(subCov);
      if (decomposition.info() != Eigen::Success || decomposition.vectorD().minCoeff() <= 0.)
        continue;

      const SelectedVec beta = decomposition.solve(rhs);
      if (decomposition.info() != Eigen::Success || !beta.allFinite())
        continue;
      for (Eigen::Index a = 0; a < ngood; ++a)
        pedestal.beta()(good[a]) = beta(a);

    }  //end loop over channels

  }  //end regress method

}  // namespace hgcaldigi

#endif  // RecoLocalCalo_HGCalRecAlgos_interface_HGCalPedestalAccumulatorHostAlgorithms_h
