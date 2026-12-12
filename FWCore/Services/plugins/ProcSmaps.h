#ifndef FWCore_Services_ProcSmaps_h
#define FWCore_Services_ProcSmaps_h

#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace edm::service {
  enum class SmapsSection : unsigned int { kSharedObject = 0, kPcm, kOtherFile, kStack, kMmap, kOther, kSize };

  struct SmapsPathInfo {
    // The full path name
    std::string path;
    std::uint64_t vsizeKB_ = 0;
    std::uint64_t rssKB_ = 0;
    std::uint64_t pssKB_ = 0;
    std::uint64_t executableSizeKB_ = 0;
  };

  struct SmapsInfo {
    static constexpr auto sectionsSize_ = static_cast<unsigned int>(SmapsSection::kSize);

    std::uint64_t privateKB_ = 0;
    std::uint64_t anonHugePagesKB_ = 0;
    std::array<std::uint64_t, sectionsSize_> sectionRss_{};
    std::array<std::uint64_t, sectionsSize_> sectionVSize_{};
    // Totals over all shared object mappings (the vsize and RSS are in sectionVSize_ and sectionRss_)
    std::array<std::uint64_t, sectionsSize_> sectionPss_{};
    std::array<std::uint64_t, sectionsSize_> sectionExecutableSize_{};

    std::uint64_t pssKB() const { return std::accumulate(sectionPss_.begin(), sectionPss_.end(), std::uint64_t{}); }
    std::uint64_t pssKB(SmapsSection section) const { return sectionPss_[static_cast<unsigned int>(section)]; }
    std::uint64_t executableSizeKB() const {
      return std::accumulate(sectionExecutableSize_.begin(), sectionExecutableSize_.end(), std::uint64_t{});
    }
    std::uint64_t executableSizeKB(SmapsSection section) const {
      return sectionExecutableSize_[static_cast<unsigned int>(section)];
    }
    std::uint64_t rssKB() const { return std::accumulate(sectionRss_.begin(), sectionRss_.end(), std::uint64_t{}); }
    std::uint64_t rssKB(SmapsSection section) const { return sectionRss_[static_cast<unsigned int>(section)]; }
    std::uint64_t vsizeKB() const {
      return std::accumulate(sectionVSize_.begin(), sectionVSize_.end(), std::uint64_t{});
    }
    std::uint64_t vsizeKB(SmapsSection section) const { return sectionVSize_[static_cast<unsigned int>(section)]; }

    // Filled only if the per-memory-mapped-file path information was requested
    std::vector<SmapsPathInfo> paths;
  };

  // Opens and parses the smaps file.
  // Returns an empty optional if the file could not be opened or read, it is
  // up to the caller to decide whether that is an error.
  // The per-memory-mapped-file path information (SmapsInfo::paths) is collected only if
  // collectPaths is true, because it requires memory allocations.

  std::optional<SmapsInfo> readProcSmaps(bool collectPaths = false);
}  // namespace edm::service

#endif
