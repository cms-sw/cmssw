#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <chrono>

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <alpaka/alpaka.hpp>

#include "DataFormats/HGCalDigi/interface/HGCalDigiHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalECONDPacketInfoHost.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingParameterHost.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalDigiDevice.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalECONDPacketInfoDevice.h"
#include "CondFormats/HGCalObjects/interface/alpaka/HGCalMappingParameterDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/alpaka/HGCalPedestalAccumulatorKernels.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/HGCalPedestalAccumulatorHostAlgorithms.h"

TEST_CASE("HGCal pedestal accumulator kernel", "[testPedestalAccumulators]") {
  using namespace ALPAKA_ACCELERATOR_NAMESPACE;
  using namespace ALPAKA_ACCELERATOR_NAMESPACE::hgcaldigi;
  using namespace cms::alpakatools;

  auto runForDigis = [&](std::size_t nDigis) {
    CAPTURE(nDigis);
    constexpr std::size_t nPackets = 1;  //1 ECON-D packet associated to the module
    constexpr uint32_t nEvents = 10000;  //number of events to accumulate

    Platform platform;
    std::vector<Device> alpakaDevices = ::alpaka::getDevs(platform);
    REQUIRE(!alpakaDevices.empty());
    const auto& alpakaDevice = alpakaDevices[0];
    Queue queue{alpakaDevice};

    constexpr uint32_t nThreads = 128;
    const uint32_t ped_groups = divide_up_by(nDigis, nThreads);
    const auto grid = make_workdiv<Acc1D>(ped_groups, nThreads);
    const uint32_t econd_groups = divide_up_by(nPackets, nThreads);
    const auto econd_grid = make_workdiv<Acc1D>(econd_groups, nThreads);
    const double pedestal = 100.;  //pedestal mean
    const double noise = 2.;       //pure channel noise
    const double tol_ped = 0.5;
    const double tol_noise = 0.5;
    const double tol_beta = 0.1;

    //digis and accumulators
    ::hgcaldigi::HGCalDigiHost hostDigis(nDigis);
    HGCalDigiDevice deviceDigis(queue, nDigis);
    ::hgcaldigi::HGCalPedestalAccumulatorsHost hostPedAccums(nDigis);
    HGCalPedestalAccumulatorsDevice devicePedAccums(queue, nDigis);
    ::hgcaldigi::HGCalPedestalsHost hostPedestals(nDigis);
    HGCalPedestalsDevice devicePedestals(queue, nDigis);

    //ECON-D packets and common mode accumulators
    ::hgcaldigi::HGCalECONDPacketInfoHost hostPackets(nPackets);
    HGCalECONDPacketInfoDevice devicePackets(queue, nPackets);
    ::hgcaldigi::HGCalCMAccumulatorsHost hostCMAccums(nPackets);
    HGCalCMAccumulatorsDevice deviceCMAccums(queue, nPackets);
    ::hgcaldigi::HGCalCMPedestalsHost hostCMPedestals(nPackets);
    HGCalCMPedestalsDevice deviceCMPedestals(queue, nPackets);

    //dense indexer (used to match ECON-D to channels, other fields can be left undefined)
    ::hgcal::HGCalDenseIndexInfoHost hostDenseIndex(nDigis);
    HGCalDenseIndexInfoDevice deviceDenseIndex(queue, nDigis);

    //
    for (std::size_t idx = 0; idx < nDigis; ++idx) {
      auto acc = hostPedAccums.view()[idx];
      acc.N() = 0.;
      acc.A() = 0.;
      acc.AA() = 0.;
      acc.AC() = ::hgcaldigi::VecCM::Zero();
      auto index = hostDenseIndex.view()[idx];
      index.modInfoIdx() = 0;
    }
    auto cmAcc = hostCMAccums.view()[0];
    cmAcc.C() = ::hgcaldigi::VecCM::Zero();
    cmAcc.CC() = ::hgcaldigi::MatCM::Zero();
    alpaka::memcpy(queue, devicePedAccums.buffer(), hostPedAccums.const_buffer());
    alpaka::memcpy(queue, deviceCMAccums.buffer(), hostCMAccums.const_buffer());
    alpaka::memcpy(queue, deviceDenseIndex.buffer(), hostDenseIndex.const_buffer());

    unsigned seed1 = std::chrono::system_clock::now().time_since_epoch().count();
    std::minstd_rand0 myrand(seed1);
    std::normal_distribution<double> gaussian(pedestal, noise);
    std::uniform_real_distribution<double> beta_pdf(-0.2, 0.8);
    VecCM beta = VecCM::Zero();
    const std::size_t nCM = 2 * nDigis / 37;
    for (std::size_t cmIndex = 0; cmIndex < nCM; ++cmIndex) {
      beta[cmIndex] = beta_pdf(myrand);
    }
    const double noise_tot = noise * sqrt(1. + beta.squaredNorm());
    auto round_and_clamp = [](double x) { return static_cast<uint16_t>(std::clamp(std::lround(x), 0l, 1023l)); };

    //loop over events
    for (uint32_t event = 0; event < nEvents; ++event) {
      //generate common mode
      for (auto cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
        hostPackets.view()[0].cm()[cmIndex] = round_and_clamp(gaussian(myrand));
      }

      //generate pedestals affected by common mode
      for (std::size_t idx = 0; idx < nDigis; ++idx) {
        double delta_ped = 0;
        for (auto cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
          const double cm = hostPackets.view()[0].cm()[cmIndex];
          delta_ped += beta[cmIndex] * (cm - pedestal);
        }
        auto ped = gaussian(myrand);
        hostDigis.view()[idx].adc() = round_and_clamp(ped + delta_ped);
      }

      //copy to device and accumulate
      alpaka::memcpy(queue, deviceDigis.buffer(), hostDigis.const_buffer());
      alpaka::memcpy(queue, devicePackets.buffer(), hostPackets.const_buffer());
      alpaka::exec<Acc1D>(queue,
                          econd_grid,
                          HGCalPedestalAccumulatorKernel_munch_commonmode{},
                          deviceCMAccums.view(),
                          devicePackets.const_view());
      alpaka::exec<Acc1D>(queue,
                          grid,
                          HGCalPedestalAccumulatorKernel_munch_pedestals{},
                          devicePedAccums.view(),
                          deviceDigis.const_view(),
                          devicePackets.const_view(),
                          deviceDenseIndex.const_view());
      alpaka::wait(queue);
    }

    //finalize computation of pedestals
    alpaka::exec<Acc1D>(queue,
                        grid,
                        HGCalPedestalAccumulatorKernel_finalizePedestals{},
                        devicePedAccums.const_view(),
                        devicePedestals.view());
    alpaka::exec<Acc1D>(queue,
                        econd_grid,
                        HGCalPedestalAccumulatorKernel_finalizeCMPedestals{},
                        deviceCMAccums.const_view(),
                        deviceCMPedestals.view());
    alpaka::wait(queue);

    //copy back the accumulators and finalized pedestals before the host regression
    alpaka::memcpy(queue, hostPedAccums.buffer(), devicePedAccums.buffer());
    alpaka::memcpy(queue, hostPedestals.buffer(), devicePedestals.buffer());
    alpaka::memcpy(queue, hostCMAccums.buffer(), deviceCMAccums.buffer());
    alpaka::memcpy(queue, hostCMPedestals.buffer(), deviceCMPedestals.buffer());
    alpaka::wait(queue);
    ::hgcaldigi::regressPedestals(hostPedAccums, hostPedestals, hostCMPedestals, hostDenseIndex);

    //verify pedestals for CM channels
    auto const finalCM = hostCMAccums.view()[0];
    auto const finalCMPed = hostCMPedestals.view()[0];
    for (auto cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
      const double mean = finalCM.C()[cmIndex] / nEvents;
      const double variance = finalCM.CC()(cmIndex, cmIndex) / nEvents - mean * mean;
      const double std = std::sqrt(std::max(0., variance));
      REQUIRE(mean == Catch::Approx(pedestal).margin(tol_ped));
      REQUIRE(finalCMPed.p()[cmIndex] == Catch::Approx(pedestal).margin(tol_ped));
      REQUIRE(std == Catch::Approx(noise).margin(tol_noise));
      REQUIRE(finalCMPed.n()[cmIndex] == Catch::Approx(noise).margin(tol_noise));
    }

    //verify pedestals for standard channels and correlation with CM channels
    for (std::size_t idx = 0; idx < nDigis; ++idx) {
      auto const acc = hostPedAccums.view()[idx];
      auto const ped = hostPedestals.view()[idx];
      REQUIRE(acc.N() == nEvents);
      const double mean = acc.A() / acc.N();
      const double variance = acc.AA() / acc.N() - mean * mean;
      const double std = std::sqrt(std::max(0., variance));
      REQUIRE(mean == Catch::Approx(pedestal).margin(tol_ped));
      REQUIRE(ped.p() == Catch::Approx(pedestal).margin(tol_ped));
      REQUIRE(std == Catch::Approx(noise_tot).margin(tol_noise));
      REQUIRE(ped.n() == Catch::Approx(noise_tot).margin(tol_noise));
      for (auto cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
        auto beta_ref = beta[cmIndex] < 0 ? 0. : beta[cmIndex];
        REQUIRE(ped.beta()[cmIndex] == Catch::Approx(beta_ref).margin(tol_beta));
      }
    }
  };

  SECTION("Full low density") { runForDigis(222); }
  SECTION("Full high density") { runForDigis(444); }
}
