// One access to a SoAConstMultiView in device code, run by testSoAConstMultiViewOutOfRange.sh: with range checking
// an out-of-range access must abort the process (or throw, on the host backend); the same access without range
// checking must complete, so that a failure can only come from the range check. The element or view is not read.
//
// Usage: <binary> <multi-view> <access> <index> [unchecked]
//   multi-view: "partial" (2 views out of 4, with 5 and 0 elements) or "empty" (no views)
//   access:     "element" (operator[]) or "view" (view())
//   index:      a number, or "size", "numViews", "MaxSize" (optionally followed by "+1")

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Portable/interface/PortableCollection.h"
#include "DataFormats/SoATemplate/interface/SoAConstMultiView.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

GENERATE_SOA_LAYOUT(RangeCheckLayout, SOA_COLUMN(int32_t, id))
using RangeCheckSoA = RangeCheckLayout<>;
using CheckedView = RangeCheckSoA::ConstView;
using UncheckedView =
    RangeCheckSoA::ConstViewTemplate<cms::soa::RestrictQualify::Default, cms::soa::RangeChecking::disabled>;
static_assert(CheckedView::rangeChecking != cms::soa::RangeChecking::disabled);

constexpr int MaxSize = 4;

struct AccessOnce {
  template <typename MultiView>
  ALPAKA_FN_ACC void operator()(Acc1D const& acc, MultiView view, int index, bool element) const {
    if (cms::alpakatools::once_per_grid(acc)) {
      if (element) {
        [[maybe_unused]] auto e = view[index];
      } else {
        [[maybe_unused]] auto v = view.view(index);
      }
    }
  }
};

template <typename View>
void access(Queue& queue,
            std::vector<PortableCollection<Device, RangeCheckSoA>> const& collections,
            int index,
            bool element) {
  SoAConstMultiView<View, MaxSize> view(collections, [](auto const& c) { return View(c.const_view()); });
  alpaka::exec<Acc1D>(queue, cms::alpakatools::make_workdiv<Acc1D>(1, 1), AccessOnce{}, view, index, element);
  alpaka::wait(queue);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: %s partial|empty element|view <index> [unchecked]\n", argv[0]);
    return EXIT_FAILURE;
  }
  const std::string config = argv[1];
  const bool element = std::string(argv[2]) == "element";
  const bool unchecked = argc > 4 and std::string(argv[4]) == "unchecked";

  auto const& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::printf("no devices for this backend\n");
    return EXIT_FAILURE;
  }
  Queue queue(devices.front());

  std::vector<PortableCollection<Device, RangeCheckSoA>> collections;
  if (config == "partial") {
    collections.emplace_back(queue, 5);
    collections.emplace_back(queue, 0);
  }
  const int size = config == "partial" ? 5 : 0;
  const int numViews = collections.size();

  std::string text = argv[3];
  const bool plusOne = text.ends_with("+1");
  if (plusOne)
    text.resize(text.size() - 2);
  int index = text == "size" ? size : text == "numViews" ? numViews : text == "MaxSize" ? MaxSize : std::stoi(text);
  if (plusOne)
    ++index;

  std::printf("%s multi-view (size %d, %d of %d views), %s %d, %s\n",
              config.c_str(),
              size,
              numViews,
              MaxSize,
              element ? "element" : "view",
              index,
              unchecked ? "without range checks" : "with range checks");
  std::fflush(stdout);
  if (unchecked)
    access<UncheckedView>(queue, collections, index, element);
  else
    access<CheckedView>(queue, collections, index, element);
  std::printf("access completed\n");
  return EXIT_SUCCESS;
}
