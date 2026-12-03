#ifndef RecoTracker_LSTCore_interface_alpaka_Common_h
#define RecoTracker_LSTCore_interface_alpaka_Common_h

#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

#include "FWCore/Utilities/interface/HostDeviceConstant.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#ifndef LST_STANDALONE
#include "FWCore/Utilities/interface/Exception.h"
#endif
#include "RecoTracker/LSTCore/interface/Common.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  using namespace ::lst;

  // Format the arguments according to the format string, and log the result as a warning.
  // Defined in LST.cc, which is compiled only by the host compiler: nvcc fails to compile std::vformat in device code
  // with GCC 16 in c++23 mode with --expt-relaxed-constexpr.
  ALPAKA_FN_HOST void lstWarningImpl(std::string_view format, std::format_args args);

  template <typename... Args>
  ALPAKA_FN_HOST ALPAKA_FN_INLINE void lstWarning(std::format_string<Args...> format, Args&&... args) {
    lstWarningImpl(format.get(), std::make_format_args(args...));
  }

  [[noreturn]] ALPAKA_FN_HOST ALPAKA_FN_INLINE void lstLogicError(std::string const& message) {
#ifdef LST_STANDALONE
    throw std::runtime_error(message);
#else
    throw cms::Exception("LogicError") << message;
#endif
  }

  // The constants below are usually used in functions like alpaka::math::min(),
  // expecting a reference (T const&) in the arguments. Hence,
  // HOST_DEVICE_CONSTANT needs to be used instead of constexpr.

  HOST_DEVICE_CONSTANT float kPi = std::numbers::pi_v<float>;
  // 15 MeV constant from the approximate Bethe-Bloch formula
  HOST_DEVICE_CONSTANT float kMulsInGeV = 0.015;
  HOST_DEVICE_CONSTANT float kMiniMulsPtScaleBarrel[6] = {0.0052, 0.0038, 0.0034, 0.0034, 0.0032, 0.0034};
  HOST_DEVICE_CONSTANT float kMiniMulsPtScaleEndcap[5] = {0.006, 0.006, 0.006, 0.006, 0.006};
  HOST_DEVICE_CONSTANT float kMiniRminMeanBarrel[6] = {
      25.007152356, 37.2186993757, 52.3104270826, 68.6658656666, 85.9770373007, 108.301772384};
  HOST_DEVICE_CONSTANT float kMiniRminMeanEndcap[5] = {
      130.992832231, 154.813883559, 185.352604327, 221.635123002, 265.022076742};
  HOST_DEVICE_CONSTANT float k2Rinv1GeVf = (kC * kB) / 2;
  HOST_DEVICE_CONSTANT float kR1GeVf = 1. / (kC * kB);
  HOST_DEVICE_CONSTANT float kSinAlphaMax = lstgeometry::kSinAlphaMax;
  // Relative slack on a creation cut copied into a counting kernel, so that codegen differences can never make the
  // count reject a candidate that creation accepts.
  HOST_DEVICE_CONSTANT float kCountCutSlack = 1.001f;
  HOST_DEVICE_CONSTANT float kDeltaZLum = 15.0;
  HOST_DEVICE_CONSTANT float kPixelPSZpitch = 0.15;
  HOST_DEVICE_CONSTANT float kStripPSZpitch = 2.4;
  HOST_DEVICE_CONSTANT float kStrip2SZpitch = 5.0;
  HOST_DEVICE_CONSTANT float kWidth2S = 0.009;
  HOST_DEVICE_CONSTANT float kDisks2SMinRadius = 60.0;
  HOST_DEVICE_CONSTANT float kWidthPS = 0.01;
  HOST_DEVICE_CONSTANT float kPt_betaMax = 7.0;
  HOST_DEVICE_CONSTANT int kNTripletThreshold = 1000;
  HOST_DEVICE_CONSTANT int kNQuintupletThreshold = 100000;
  HOST_DEVICE_CONSTANT int kLogicalOTLayers = 11;  // logical OT layers are 1..11
  // pLS radius of 5 GeV. Below it the pT5 r-z and rPhi chi2 cuts check the pLS-to-T5 pairing; at or above it
  // there are no such cuts, and pT5s whose score exceeds kpT5DemoteScore are written as T5 track candidates.
  HOST_DEVICE_CONSTANT float kpT5HighPtRadius = 5.0f * kR1GeVf;
  // pT5s above 5 GeV whose score (pLS-to-T5 rPhiChiSquared) exceeds this are written as T5 track candidates.
  HOST_DEVICE_CONSTANT float kpT5DemoteScore = 200.f;
  HOST_DEVICE_CONSTANT auto kMaxPLSHitBitsInHitsSoA = ::lst::kMaxPLSHitBitsInHitsSoA;

  HOST_DEVICE_CONSTANT float kMiniDeltaTilted[3] = {0.26f, 0.26f, 0.26f};
  HOST_DEVICE_CONSTANT float kMiniDeltaFlat[6] = {0.26f, 0.16f, 0.16f, 0.18f, 0.18f, 0.18f};
  HOST_DEVICE_CONSTANT float kMiniDeltaLooseTilted[3] = {0.4f, 0.4f, 0.4f};
  HOST_DEVICE_CONSTANT float kMiniDeltaEndcap[5][15] = {
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f}};

  namespace dnn {

    // Common constants for both DNNs
    HOST_DEVICE_CONSTANT float kPhi_norm = kPi;
    HOST_DEVICE_CONSTANT float kEtaSize = 0.25f;  // Bin size in eta.
    constexpr unsigned int kPtBins = 2;
    constexpr unsigned int kEtaBins = 10;

    namespace plsembdnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 4.0f;
      HOST_DEVICE_CONSTANT float kEtaErr_norm = 0.00139f;
      HOST_DEVICE_CONSTANT float kWP[kEtaBins] = {
          0.9235f, 0.8974f, 0.9061f, 0.9431f, 0.8262f, 0.7998f, 0.7714f, 0.7017f, 0.6749f, 0.6624f};
    }  // namespace plsembdnn

    namespace t3dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 224.149505f;
      HOST_DEVICE_CONSTANT float kR_max = 98.932365f;
      HOST_DEVICE_CONSTANT unsigned int kOutputFeatures = 3;
      HOST_DEVICE_CONSTANT float kWp_prompt[kPtBins][kEtaBins] = {
          {0.4957f, 0.5052f, 0.5201f, 0.5340f, 0.4275f, 0.4708f, 0.4890f, 0.4932f, 0.5400f, 0.5449f},
          {0.0302f, 0.0415f, 0.0994f, 0.1791f, 0.1960f, 0.2467f, 0.3227f, 0.3242f, 0.2367f, 0.2187f}};
      HOST_DEVICE_CONSTANT float kWp_displaced[kPtBins][kEtaBins] = {
          {0.0334f, 0.0504f, 0.0748f, 0.0994f, 0.1128f, 0.1123f, 0.1118f, 0.1525f, 0.1867f, 0.1847f},
          {0.0091f, 0.0075f, 0.0350f, 0.0213f, 0.0435f, 0.0676f, 0.1957f, 0.1649f, 0.1080f, 0.1046f}};
    }  // namespace t3dnn

    namespace t5dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      HOST_DEVICE_CONSTANT float kLogDcaMax = 1.4913617f;  // log10(1 + 30 cm)
      constexpr unsigned int kOutputFeatures = 3;
      // Extra DNN inputs computed from the candidate's MDs
      struct ExtraFeatures {
        float mdDirMeanW;    // MD direction log-likelihood, mean over the MDs
        float mdDirMaxW;     // MD direction log-likelihood, largest
        float nT3OutMid;     // T3s leaving the middle MD
        float nT3OutFirst;   // T3s leaving the first MD
        float nMDFirstMod;   // MDs in the first module
        float dcaXY;         // dcaXY of the circle through the anchors
        float mdDirMaxPull;  // MD direction pull, largest (not a DNN input: used by the T4 cut)
      };
      // keeps 0.95 of fully matched T5s per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.8838f, 0.8933f, 0.9270f, 0.9192f, 0.8223f, 0.8524f, 0.9099f, 0.9383f, 0.9640f, 0.9608f},
          {0.9761f, 0.9744f, 0.9855f, 0.9765f, 0.9327f, 0.8803f, 0.8803f, 0.8978f, 0.9049f, 0.8822f}};
    }  // namespace t5dnn

    namespace pt3dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;

      // 95% sig-efficiency for abs(eta) <= 1.25, 84% for abs(eta) > 1.25
      HOST_DEVICE_CONSTANT float kWp_pT3[kEtaBins] = {
          0.6288f, 0.8014f, 0.7218f, 0.743f, 0.7519f, 0.8633f, 0.6934f, 0.6983f, 0.6502f, 0.7037f};
      // 95% sig-efficiency for high pT bin
      HOST_DEVICE_CONSTANT float kWpHigh_pT3 = 0.657f;
      // 99.5% sig-efficiency for abs(eta) <= 1.25, 99% for abs(eta) > 1.25
      HOST_DEVICE_CONSTANT float kWp_pT5[kEtaBins] = {
          0.1227f, 0.1901f, 0.218f, 0.3438f, 0.1011f, 0.1502f, 0.0391f, 0.0471f, 0.1444f, 0.1007f};
      // 99.5% signal efficiency for high pT bin
      HOST_DEVICE_CONSTANT float kWpHigh_pT5 = 0.1498f;

      // kWp's must be defined with inline static in the structs to compile.
      struct pT3WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i) { return kWp_pT3[i]; }
        ALPAKA_FN_ACC static inline float wpHigh() { return kWpHigh_pT3; }
      };
      struct pT5WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i) { return kWp_pT5[i]; }
        ALPAKA_FN_ACC static inline float wpHigh() { return kWpHigh_pT5; }
      };
    }  // namespace pt3dnn

    namespace t4dnn {
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      // keeps 0.9 of fully matched displaced T4s per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.0554f, 0.0925f, 0.2298f, 0.3026f, 0.1253f, 0.1596f, 0.3271f, 0.1529f, 0.1166f, 0.0593f},
          {0.0129f, 0.5345f, 0.2326f, 0.3337f, 0.1134f, 0.0325f, 0.1085f, 0.0919f, 0.3781f, 0.0417f}};
    }  // namespace t4dnn

  }  // namespace dnn

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
