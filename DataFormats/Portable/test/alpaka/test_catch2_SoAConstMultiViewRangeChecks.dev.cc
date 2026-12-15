#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <alpaka/alpaka.hpp>

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "DataFormats/Portable/interface/PortableCollection.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/SoATemplate/interface/SoAConstMultiView.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

// Range checks of SoAConstMultiView with range checking enabled: every valid global index and every view can be read
// in device code, and every out-of-range index throws on the host. Out-of-range accesses in device code abort the
// process, so they are tested by testSoAConstMultiViewOutOfRange.sh. Empty views at the start, in the middle or at the
// end, and sizes smaller than the collections, are covered by test_catch2_SoAConstMultiView.dev.cc.

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

GENERATE_SOA_LAYOUT(RangeCheckLayout, SOA_COLUMN(int32_t, id))
using RangeCheckSoA = RangeCheckLayout<>;
using ConstView = RangeCheckSoA::ConstView;
static_assert(ConstView::rangeChecking != cms::soa::RangeChecking::disabled);

struct ReadElements {
  template <typename MultiView>
  ALPAKA_FN_ACC void operator()(Acc1D const& acc, MultiView view, int32_t* out) const {
    for (auto i : cms::alpakatools::uniform_elements(acc, view.size())) {
      out[i] = view[i].id();
    }
  }
};

struct ReadViewSizes {
  template <typename MultiView>
  ALPAKA_FN_ACC void operator()(Acc1D const& acc, MultiView view, int32_t* out) const {
    for (auto j : cms::alpakatools::uniform_elements(acc, view.numViews())) {
      out[j] = view.view(j).metadata().size();
    }
  }
};

// Build collections with the given numbers of elements, where element k of collection v stores (v << 16 | k), and
// multi-views of them.
template <int MaxSize>
void checkMultiView(Queue& queue, std::vector<int> const& elements) {
  using MultiView = SoAConstMultiView<ConstView, MaxSize>;
  const int numViews = elements.size();

  std::vector<PortableHostCollection<RangeCheckSoA>> hostCollections;
  std::vector<PortableCollection<Device, RangeCheckSoA>> deviceCollections;
  int total = 0;
  for (int v = 0; v < numViews; ++v) {
    hostCollections.emplace_back(cms::alpakatools::host(), elements[v]);
    for (int k = 0; k < elements[v]; ++k)
      hostCollections.back().view()[k].id() = v << 16 | k;
    deviceCollections.emplace_back(queue, elements[v]);
    alpaka::memcpy(queue, deviceCollections.back().buffer(), hostCollections.back().buffer());
    total += elements[v];
  }

  // out-of-range accesses on the host
  MultiView hostView(hostCollections);
  REQUIRE(hostView.size() == total);
  REQUIRE(hostView.numViews() == numViews);
  for (int index : {-1, INT_MIN, total, total + 1, INT_MAX}) {
    CAPTURE(index);
    REQUIRE_THROWS_AS(hostView[index], std::out_of_range);
  }
  for (int index : {-1, numViews, MaxSize}) {
    CAPTURE(index);
    REQUIRE_THROWS_AS(hostView.view(index), std::out_of_range);
  }

  // every valid index and every view in device code
  MultiView deviceView(deviceCollections);
  auto elements_d = cms::alpakatools::make_device_buffer<int32_t[]>(queue, total);
  auto elements_h = cms::alpakatools::make_host_buffer<int32_t[]>(queue, total);
  auto sizes_d = cms::alpakatools::make_device_buffer<int32_t[]>(queue, numViews);
  auto sizes_h = cms::alpakatools::make_host_buffer<int32_t[]>(queue, numViews);
  const auto workDiv = cms::alpakatools::make_workdiv<Acc1D>(1, 64);
  alpaka::exec<Acc1D>(queue, workDiv, ReadElements{}, deviceView, elements_d.data());
  alpaka::exec<Acc1D>(queue, workDiv, ReadViewSizes{}, deviceView, sizes_d.data());
  alpaka::memcpy(queue, elements_h, elements_d);
  alpaka::memcpy(queue, sizes_h, sizes_d);
  alpaka::wait(queue);

  int i = 0;
  for (int v = 0; v < numViews; ++v) {
    REQUIRE(sizes_h[v] == elements[v]);
    for (int k = 0; k < elements[v]; ++k, ++i) {
      CAPTURE(i);
      REQUIRE(elements_h[i] == (v << 16 | k));
    }
  }
}

TEST_CASE("SoAConstMultiView range checks") {
  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    FAIL("No devices available for the " EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE) " backend.");
  }
  Queue queue(devices.front());

  SECTION("All views used") { checkMultiView<4>(queue, {10, 20, 1, 15}); }
  SECTION("No views") { checkMultiView<4>(queue, {}); }
  SECTION("MaxSize 1") { checkMultiView<1>(queue, {16}); }
  SECTION("One view out of 32") { checkMultiView<32>(queue, {7}); }
  SECTION("32 views, some empty") {
    checkMultiView<32>(
        queue, {3, 0, 5, 1, 0, 0, 2, 9, 4, 1, 1, 1, 6, 0, 2, 8, 3, 3, 1, 0, 7, 2, 2, 5, 1, 0, 4, 4, 1, 2, 3, 6});
  }
  SECTION("All views empty") { checkMultiView<4>(queue, {0, 0, 0}); }
}
