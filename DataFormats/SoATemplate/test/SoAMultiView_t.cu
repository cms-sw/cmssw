#include <Eigen/Core>
#include <Eigen/Dense>

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "DataFormats/SoATemplate/interface/SoABlocks.h"
#include "DataFormats/SoATemplate/interface/SoAConstMultiView.h"

#include "HeterogeneousCore/CUDAUtilities/interface/cudaCheck.h"
#include "HeterogeneousCore/CUDAUtilities/interface/requireDevices.h"

GENERATE_SOA_LAYOUT(SoAPositionTemplate,
                    SOA_COLUMN(float, x),
                    SOA_COLUMN(float, y),
                    SOA_COLUMN(float, z),
                    SOA_SCALAR(int, s1),
                    SOA_SCALAR(float, s2))

using SoAPosition = SoAPositionTemplate<>;
using SoAPositionView = SoAPosition::View;
using SoAPositionConstView = SoAPosition::ConstView;
using SoAPositionMultiView = SoAConstMultiView<SoAPositionConstView, 5>;

GENERATE_SOA_LAYOUT(SoAPCATemplate,
                    SOA_COLUMN(float, vector_1),
                    SOA_COLUMN(float, vector_2),
                    SOA_COLUMN(float, vector_3),
                    SOA_EIGEN_COLUMN(Eigen::Vector3d, candidateDirection))

using SoAPCA = SoAPCATemplate<>;
using SoAPCAView = SoAPCA::View;
using SoAPCAConstView = SoAPCA::ConstView;
using SoAPCAMultiView = SoAConstMultiView<SoAPCAConstView, 5>;

GENERATE_SOA_BLOCKS(SoABlocksTemplate, SOA_BLOCK(position, SoAPositionTemplate), SOA_BLOCK(pca, SoAPCATemplate))

using SoA = SoABlocksTemplate<>;
using SoAView = SoA::View;
using SoAConstView = SoA::ConstView;

__global__ void checkPositionMultiView(SoAPositionMultiView view, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= view.size())
    return;

  // For s1 we take the sum of all s1 values in the view, for s2 we take the value from the first view
  int s1 = 0;
  for (int j = 0; j < view.numViews(); ++j) {
    const auto v = view.view(j);
    if (v.metadata().size() > 0)
      s1 += v.s1();
  }
  float s2 = 0.f;
  for (int j = 0; j < view.numViews(); ++j) {
    auto v = view.view(j);
    if (v.metadata().size() > 0) {
      s2 = v.s2();
      break;
    }
  }

  auto si = view[i];
  output[i] = si.x() * si.x() + si.y() * si.y() + si.z() * si.z() + static_cast<float>(s1) + s2;
}

__global__ void checkPCAMultiView(SoAPCAMultiView view, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= view.size())
    return;
  auto si = view[i];
  output[i] = si.vector_1() * si.vector_1() + si.vector_2() * si.vector_2() + si.vector_3() * si.vector_3() +
              static_cast<float>(si.candidateDirection().squaredNorm());
}

void checkPositionResults(SoAPositionMultiView& hostPositionMultiView, std::vector<float>& h_outputPosition) {
  // Check results
  for (cms::soa::size_type i = 0; i < hostPositionMultiView.size(); ++i) {
    int s1 = 0;
    for (int j = 0; j < hostPositionMultiView.numViews(); ++j) {
      const auto v = hostPositionMultiView.view(j);
      if (v.metadata().size() > 0)
        s1 += v.s1();
    }

    float s2 = 0.f;
    for (int j = 0; j < hostPositionMultiView.numViews(); ++j) {
      auto v = hostPositionMultiView.view(j);
      if (v.metadata().size() > 0) {
        s2 = v.s2();
        break;
      }
    }

    const auto si = hostPositionMultiView[i];
    const float expected = si.x() * si.x() + si.y() * si.y() + si.z() * si.z() + static_cast<float>(s1) + s2;
    REQUIRE(h_outputPosition[i] == Catch::Approx(expected).margin(1e-5));
  }
}

void checkPCAResults(SoAPCAMultiView& pcaMultiView,
                     std::vector<float>& h_outputPCA,
                     SoAView& h_view1,
                     SoAView& h_view2,
                     std::array<cms::soa::size_type, 2>& sizes1) {
  // Check results
  for (cms::soa::size_type i = 0; i < pcaMultiView.size(); ++i) {
    const auto si = i < sizes1[1] ? h_view1.pca()[i] : h_view2.pca()[i - sizes1[1]];

    const float expected = si.vector_1() * si.vector_1() + si.vector_2() * si.vector_2() +
                           si.vector_3() * si.vector_3() + static_cast<float>(si.candidateDirection().squaredNorm());

    REQUIRE(h_outputPCA[i] == Catch::Approx(expected).margin(1e-5));
  }
}

TEST_CASE("SoAConstMultiViewCUDA") {
  std::array<cms::soa::size_type, 2> sizes1{{17, 23}};
  // buffer size
  const cms::soa::size_type bufferSize1 = SoA::computeDataSize(sizes1);

  std::byte* h_buf1 = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_buf1, bufferSize1));
  SoA h_soaLayout1(h_buf1, sizes1);
  SoAView h_view1(h_soaLayout1);

  // fill up
  for (cms::soa::size_type i = 0; i < sizes1[0]; i++) {
    h_view1.position()[i].x() = static_cast<float>(i);
    h_view1.position()[i].y() = static_cast<float>(i) * 2.0f;
    h_view1.position()[i].z() = static_cast<float>(i) * 3.0f;
  }
  h_view1.position().s1() = 21;
  h_view1.position().s2() = 21.23;
  for (cms::soa::size_type i = 0; i < sizes1[1]; i++) {
    h_view1.pca()[i].vector_1() = static_cast<float>(i);
    h_view1.pca()[i].vector_2() = static_cast<float>(i) * 2.0f;
    h_view1.pca()[i].vector_3() = static_cast<float>(i) * 3.0f;
    h_view1.pca()[i].candidateDirection() = Eigen::Vector3d(i, i * 2.0, i * 3.0);
  }

  std::array<cms::soa::size_type, 2> sizes2{{11, 17}};

  const cms::soa::size_type bufferSize2 = SoA::computeDataSize(sizes2);
  std::byte* h_buf2 = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_buf2, bufferSize2));
  SoA h_soaLayout2(h_buf2, sizes2);
  SoAView h_view2(h_soaLayout2);

  // fill up
  for (cms::soa::size_type i = 0; i < sizes2[0]; i++) {
    h_view2.position()[i].x() = static_cast<float>(i) * 10.0f;
    h_view2.position()[i].y() = static_cast<float>(i) * 11.0f;
    h_view2.position()[i].z() = static_cast<float>(i) * 12.0f;
  }
  h_view2.position().s1() = 42;
  h_view2.position().s2() = 42.43;
  for (cms::soa::size_type i = 0; i < sizes2[1]; i++) {
    h_view2.pca()[i].vector_1() = static_cast<float>(i) * 17.0f;
    h_view2.pca()[i].vector_2() = static_cast<float>(i) * 18.0f;
    h_view2.pca()[i].vector_3() = static_cast<float>(i) * 19.0f;
    h_view2.pca()[i].candidateDirection() = Eigen::Vector3d(i * 111.0, i * 222.0, i * 333.0);
  }

  std::byte* d_buf1 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf1, bufferSize1));
  SoA d_soahdLayout1(d_buf1, sizes1);
  SoAConstView d_Constview(d_soahdLayout1);

  std::byte* d_buf2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf2, bufferSize2));
  SoA d_soahdLayout2(d_buf2, sizes2);
  SoAConstView d_Constview2(d_soahdLayout2);

  CUDA_CHECK(cudaMemcpy(d_buf1, h_buf1, bufferSize1, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_buf2, h_buf2, bufferSize2, cudaMemcpyHostToDevice));

  std::vector<SoA> deviceSoAs;
  deviceSoAs.push_back(d_soahdLayout1);
  deviceSoAs.push_back(d_soahdLayout2);

  // for the position multi view we restrict the iteration range for both views
  std::vector<int> usedSizesForMultiview{5, 7};
  std::vector<SoA> hostSoAs;
  hostSoAs.push_back(h_soaLayout1);
  hostSoAs.push_back(h_soaLayout2);

  SECTION("Test with 2 views") {
    SoAPositionMultiView hostPositionMultiView(
        hostSoAs, [](SoA layout) -> auto { return SoAPositionConstView(layout.position()); }, usedSizesForMultiview);

    // for the position multi view we restrict the iteration range for both views
    SoAPositionMultiView positionMultiView(
        deviceSoAs, [](SoA layout) -> auto { return SoAPositionConstView(layout.position()); }, usedSizesForMultiview);
    SoAPCAMultiView pcaMultiView(deviceSoAs, [](SoA layout) -> auto { return SoAPCAConstView(layout.pca()); });

    REQUIRE(positionMultiView.size() == usedSizesForMultiview[0] + usedSizesForMultiview[1]);
    REQUIRE(pcaMultiView.size() == sizes1[1] + sizes2[1]);
    REQUIRE(hostPositionMultiView.size() == usedSizesForMultiview[0] + usedSizesForMultiview[1]);

    REQUIRE(positionMultiView.numViews() == 2);
    REQUIRE(pcaMultiView.numViews() == 2);
    REQUIRE(hostPositionMultiView.numViews() == 2);

    float* d_outputPosition = nullptr;
    const cms::soa::size_type outputSizePosition = positionMultiView.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_outputPosition, outputSizePosition));
    checkPositionMultiView<<<(positionMultiView.size() + 255) / 256, 256>>>(positionMultiView, d_outputPosition);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_outputPosition(positionMultiView.size());
    CUDA_CHECK(cudaMemcpy(h_outputPosition.data(), d_outputPosition, outputSizePosition, cudaMemcpyDeviceToHost));

    float* d_outputPCA = nullptr;
    const cms::soa::size_type outputSizePCA = pcaMultiView.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_outputPCA, outputSizePCA));
    checkPCAMultiView<<<(pcaMultiView.size() + 255) / 256, 256>>>(pcaMultiView, d_outputPCA);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_outputPCA(pcaMultiView.size());
    CUDA_CHECK(cudaMemcpy(h_outputPCA.data(), d_outputPCA, outputSizePCA, cudaMemcpyDeviceToHost));

    checkPositionResults(hostPositionMultiView, h_outputPosition);
    checkPCAResults(pcaMultiView, h_outputPCA, h_view1, h_view2, sizes1);

    CUDA_CHECK(cudaFree(d_outputPosition));
  }

  SECTION("Empty MultiView") {
    SoAPositionMultiView emptyMultiView{};
    REQUIRE(emptyMultiView.size() == 0);
    REQUIRE(emptyMultiView.numViews() == 0);
  }

  SECTION("Empty View at the beginnig") {
    // insert empty SoA layout at the beginning
    hostSoAs.insert(hostSoAs.begin(), SoA{});
    SoAPositionMultiView hostPositionMultiView(
        hostSoAs, [](SoA layout) -> auto { return SoAPositionConstView(layout.position()); });

    SoAPositionMultiView positionMultiView{};
    SoAPositionConstView emptyPositionConstView{};
    positionMultiView.addView(emptyPositionConstView, emptyPositionConstView.metadata().size());
    positionMultiView.addView(h_view1.position(), h_view1.position().metadata().size());
    positionMultiView.addView(h_view2.position(), h_view2.position().metadata().size());

    REQUIRE(positionMultiView.numViews() == 3);
    REQUIRE(positionMultiView.size() == h_view1.position().metadata().size() + h_view2.position().metadata().size());
    REQUIRE(hostPositionMultiView.numViews() == 3);
    REQUIRE(hostPositionMultiView.size() ==
            h_view1.position().metadata().size() + h_view2.position().metadata().size());

    float* d_outputPosition = nullptr;
    const cms::soa::size_type outputSizePosition = positionMultiView.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_outputPosition, outputSizePosition));
    checkPositionMultiView<<<(positionMultiView.size() + 255) / 256, 256>>>(positionMultiView, d_outputPosition);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_outputPosition(positionMultiView.size());
    CUDA_CHECK(cudaMemcpy(h_outputPosition.data(), d_outputPosition, outputSizePosition, cudaMemcpyDeviceToHost));

    checkPositionResults(hostPositionMultiView, h_outputPosition);
    CUDA_CHECK(cudaFree(d_outputPosition));
  }

  SECTION("Empty View in the middle") {
    // insert empty SoA layout at the beginning
    hostSoAs.insert(hostSoAs.begin() + 1, SoA{});
    SoAPositionMultiView hostPositionMultiView(
        hostSoAs, [](SoA layout) -> auto { return SoAPositionConstView(layout.position()); });

    SoAPositionMultiView positionMultiView{};
    SoAPositionConstView emptyPositionConstView{};
    positionMultiView.addView(h_view1.position(), h_view1.position().metadata().size());
    positionMultiView.addView(emptyPositionConstView, emptyPositionConstView.metadata().size());
    positionMultiView.addView(h_view2.position(), h_view2.position().metadata().size());

    REQUIRE(positionMultiView.numViews() == 3);
    REQUIRE(positionMultiView.size() == h_view1.position().metadata().size() + h_view2.position().metadata().size());
    REQUIRE(hostPositionMultiView.numViews() == 3);
    REQUIRE(hostPositionMultiView.size() ==
            h_view1.position().metadata().size() + h_view2.position().metadata().size());

    float* d_outputPosition = nullptr;
    const cms::soa::size_type outputSizePosition = positionMultiView.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_outputPosition, outputSizePosition));
    checkPositionMultiView<<<(positionMultiView.size() + 255) / 256, 256>>>(positionMultiView, d_outputPosition);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_outputPosition(positionMultiView.size());
    CUDA_CHECK(cudaMemcpy(h_outputPosition.data(), d_outputPosition, outputSizePosition, cudaMemcpyDeviceToHost));

    checkPositionResults(hostPositionMultiView, h_outputPosition);
    CUDA_CHECK(cudaFree(d_outputPosition));
  }

  SECTION("Empty View at the end") {
    // insert empty SoA layout at the beginning
    hostSoAs.push_back(SoA{});
    SoAPositionMultiView hostPositionMultiView(
        hostSoAs, [](SoA layout) -> auto { return SoAPositionConstView(layout.position()); });

    SoAPositionMultiView positionMultiView{};
    SoAPositionConstView emptyPositionConstView{};
    positionMultiView.addView(h_view1.position(), h_view1.position().metadata().size());
    positionMultiView.addView(h_view2.position(), h_view2.position().metadata().size());
    positionMultiView.addView(emptyPositionConstView, emptyPositionConstView.metadata().size());

    REQUIRE(positionMultiView.numViews() == 3);
    REQUIRE(positionMultiView.size() == h_view1.position().metadata().size() + h_view2.position().metadata().size());
    REQUIRE(hostPositionMultiView.numViews() == 3);
    REQUIRE(hostPositionMultiView.size() ==
            h_view1.position().metadata().size() + h_view2.position().metadata().size());

    float* d_outputPosition = nullptr;
    const cms::soa::size_type outputSizePosition = positionMultiView.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_outputPosition, outputSizePosition));
    checkPositionMultiView<<<(positionMultiView.size() + 255) / 256, 256>>>(positionMultiView, d_outputPosition);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_outputPosition(positionMultiView.size());
    CUDA_CHECK(cudaMemcpy(h_outputPosition.data(), d_outputPosition, outputSizePosition, cudaMemcpyDeviceToHost));

    checkPositionResults(hostPositionMultiView, h_outputPosition);
    CUDA_CHECK(cudaFree(d_outputPosition));
  }

  CUDA_CHECK(cudaFreeHost(h_buf1));
  CUDA_CHECK(cudaFreeHost(h_buf2));
  CUDA_CHECK(cudaFree(d_buf1));
  CUDA_CHECK(cudaFree(d_buf2));
}
