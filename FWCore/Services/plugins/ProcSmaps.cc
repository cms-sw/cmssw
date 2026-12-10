#include "ProcSmaps.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <optional>
#include <fcntl.h>
#include <string_view>
#include <unordered_map>
#include <unistd.h>

namespace {
  struct Mapping {
    edm::service::SmapsSection section = edm::service::SmapsSection::kOther;
    std::string path;
    bool executable = false;
    std::uint64_t vsizeKB_ = 0;
    std::uint64_t rssKB_ = 0;
    std::uint64_t pssKB_ = 0;
  };

  bool isSharedLibrary(std::string_view path) {
    auto const position = path.rfind(".so");
    if (position == std::string_view::npos) {
      return false;
    }
    auto const suffix = path.substr(position + 3);
    return suffix.empty() or suffix.front() == '.';
  }

  bool isMappingHeader(std::string_view line) {
    auto const dash = line.find('-');
    auto const space = line.find(' ');
    if (dash == std::string_view::npos or space == std::string_view::npos or dash > space) {
      return false;
    }
    // matches the pattern of a mapping header line in /proc/self/smaps
    // The line should start with hexadecimal addresses, followed by a dash, more hexadecimal addresses, and then a space.
    // matches lines like these
    // 7eff0bea3000-7eff0becc000 r-xp 00002000 08:02 17615                      /usr/lib64/ld-linux-x86-64.so.2
    // 7fa111600000-7fa111c00000 rw-p 00000000 00:00 0
    return std::all_of(line.begin(), line.begin() + dash, [](auto c) { return std::isxdigit(c); }) and
           std::all_of(line.begin() + dash + 1, line.begin() + space, [](auto c) { return std::isxdigit(c); });
  }

  // Returns the next whitespace-delimited token of line, and removes it (and the leading whitespace) from line
  std::string_view nextToken(std::string_view& line) {
    auto const first = line.find_first_not_of(' ');
    if (first == std::string_view::npos) {
      line = {};
      return {};
    }
    line.remove_prefix(first);
    auto const last = line.find(' ');
    auto const token = line.substr(0, last);
    line.remove_prefix(last == std::string_view::npos ? line.size() : last);
    return token;
  }

  // Parses a mapping header line, reusing the storage of mapping.path
  void parseHeader(std::string_view line, Mapping& mapping, bool collectPaths_) {
    mapping.section = edm::service::SmapsSection::kOther;
    mapping.executable = false;
    mapping.vsizeKB_ = 0;
    mapping.rssKB_ = 0;
    mapping.pssKB_ = 0;
    mapping.path.clear();

    nextToken(line);  // addresses
    auto const permissions = nextToken(line);
    nextToken(line);  // offset
    nextToken(line);  // device
    nextToken(line);  // inode
    mapping.executable = permissions.size() > 2 and permissions[2] == 'x';

    // The remainder of the line is the path, which may contain spaces
    auto const first = line.find_first_not_of(' ');
    if (first == std::string_view::npos) {
      mapping.section = edm::service::SmapsSection::kMmap;
      return;
    }
    auto const path = line.substr(first);
    if (path.front() == '/') {
      if (path.ends_with(".pcm")) {
        mapping.section = edm::service::SmapsSection::kPcm;
      } else if (isSharedLibrary(path)) {
        mapping.section = edm::service::SmapsSection::kSharedObject;
      } else {
        mapping.section = edm::service::SmapsSection::kOtherFile;
      }
      // The path is needed only for the per-memory-mapped-file information (shared objects, PCMs, and other files)
      if (collectPaths_ and (mapping.section == edm::service::SmapsSection::kSharedObject or
                             mapping.section == edm::service::SmapsSection::kPcm or
                             mapping.section == edm::service::SmapsSection::kOtherFile)) {
        mapping.path.assign(path);
      }
    } else if (path == "[stack]") {
      mapping.section = edm::service::SmapsSection::kStack;
    }
  }

  std::uint64_t valueKB(std::string_view line) {
    auto const colon = line.find(':');
    if (colon == std::string_view::npos) {
      return 0;
    }
    auto const first = line.find_first_not_of(' ', colon + 1);
    if (first == std::string_view::npos) {
      return 0;
    }
    std::uint64_t value = 0;
    std::from_chars(line.data() + first, line.data() + line.size(), value);
    return value;
  }
}  // namespace

// Parses the content of an smaps file read from the open file descriptor fd.
// The per-memory-mapped-file information (SmapsInfo::paths) is collected only if
// collectPaths is true, because it requires memory allocations.
// Returns an empty optional if reading the file failed.

namespace edm::service {
  std::optional<SmapsInfo> parseProcSmaps(int fd, bool collectPaths_) {
    SmapsInfo result;
    std::unordered_map<std::string, SmapsPathInfo> paths;
    Mapping mapping;
    bool haveMapping = false;

    auto finishMapping = [&]() {
      if (not haveMapping) {
        return;
      }
      auto const index = static_cast<unsigned int>(mapping.section);
      result.sectionVSize_[index] += mapping.vsizeKB_;
      result.sectionRss_[index] += mapping.rssKB_;
      result.sectionPss_[index] += mapping.pssKB_;
      if (mapping.executable and
          (mapping.section == SmapsSection::kSharedObject or mapping.section == SmapsSection::kPcm or
           mapping.section == SmapsSection::kOtherFile)) {
        result.sectionExecutableSize_[index] += mapping.vsizeKB_;
      }
      if (collectPaths_ and (mapping.section == SmapsSection::kSharedObject or mapping.section == SmapsSection::kPcm or
                             mapping.section == SmapsSection::kOtherFile)) {
        auto it = paths.find(mapping.path);
        if (it == paths.end()) {
          it = paths.emplace(mapping.path, SmapsPathInfo{}).first;
        }
        auto& pathInfo = it->second;
        pathInfo.vsizeKB_ += mapping.vsizeKB_;
        pathInfo.rssKB_ += mapping.rssKB_;
        pathInfo.pssKB_ += mapping.pssKB_;
        if (mapping.executable) {
          pathInfo.executableSizeKB_ += mapping.vsizeKB_;
        }
      }
    };

    auto processLine = [&](std::string_view line) {
      if (isMappingHeader(line)) {
        finishMapping();
        parseHeader(line, mapping, collectPaths_);
        haveMapping = true;
      } else if (line.starts_with("Private_Clean:") or line.starts_with("Private_Dirty:")) {
        result.privateKB_ += valueKB(line);
      } else if (line.starts_with("Pss:")) {
        auto const value = valueKB(line);
        mapping.pssKB_ += value;
      } else if (line.starts_with("AnonHugePages:")) {
        result.anonHugePagesKB_ += valueKB(line);
      } else if (line.starts_with("Rss:")) {
        mapping.rssKB_ += valueKB(line);
      } else if (line.starts_with("Size:")) {
        mapping.vsizeKB_ += valueKB(line);
      }
    };

    // The read buffer is on the stack, in order to avoid memory allocations
    // while reading the file (that could change the content of smaps).
    std::array<char, 64 * 1024> buffer;
    std::size_t filled = 0;  // number of bytes in the buffer that are not yet processed
    bool eof = false;
    while (not eof) {
      auto const n = ::read(fd, buffer.data() + filled, buffer.size() - filled);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return std::nullopt;
      }
      eof = (n == 0);
      filled += static_cast<std::size_t>(n);

      // Process all complete lines in the buffer
      std::string_view data(buffer.data(), filled);
      std::size_t processed = 0;
      while (true) {
        auto const newline = data.find('\n', processed);
        if (newline == std::string_view::npos) {
          break;
        }
        processLine(data.substr(processed, newline - processed));
        processed = newline + 1;
      }
      if (eof) {
        // last line without a trailing newline
        if (processed < filled) {
          processLine(data.substr(processed));
        }
        break;
      }
      if (processed == 0 and filled == buffer.size()) {
        // A line longer than the buffer; no valid smaps line is, so discard the data
        filled = 0;
      } else {
        // Move the incomplete last line to the beginning of the buffer
        std::memmove(buffer.data(), buffer.data() + processed, filled - processed);
        filled -= processed;
      }
    }
    finishMapping();

    if (collectPaths_) {
      // Report the full paths of the mapped files.

      result.paths.reserve(paths.size());
      for (auto& [path, pathInfo] : paths) {
        pathInfo.path = path;
        result.paths.emplace_back(std::move(pathInfo));
      }
    }
    return result;
  }

  std::optional<SmapsInfo> readProcSmaps(bool collectPaths) {
    std::string const& path = "/proc/self/smaps";
    int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      return std::nullopt;
    }
    struct FdCloser {
      int fd;
      ~FdCloser() { ::close(fd); }
    } closer{fd};
    return parseProcSmaps(fd, collectPaths);
  }
}  // namespace edm::service
