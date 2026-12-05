#include "DataFormats/Provenance/interface/ModuleDescription.h"
#include "FWCore/Framework/interface/ComponentDescription.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"

#include "ProcSmaps.h"

#include <algorithm>
#include <fstream>
#include <string>
#include <format>
#include <optional>

#include <nlohmann/json.hpp>

namespace edm::service {
  using json = nlohmann::json;
  class MemoryMappedFilesReport {
  public:
    MemoryMappedFilesReport(edm::ParameterSet const&, edm::ActivityRegistry&);

    static void fillDescriptions(edm::ConfigurationDescriptions&);

  private:
    // Prints a summary of the memory used by memory mapped files.
    // If reportMemoryMappedFilesPaths is true the memory used by each individual path
    // is written to a text file, named after signalName with the spaces replaced
    // by underscores, in the current working directory.
    void report(std::string const& signalName,
                std::optional<std::string> const& moduleLabel = std::nullopt,
                std::optional<std::string> const& moduleType = std::nullopt) const;
    void reportJson(std::string const& signalName,
                    std::optional<std::string> const& moduleLabel = std::nullopt,
                    std::optional<std::string> const& moduleType = std::nullopt) const;

    bool allModules_;
    bool collectPaths_;
  };

  MemoryMappedFilesReport::MemoryMappedFilesReport(edm::ParameterSet const& iPS, edm::ActivityRegistry& registry)
      : allModules_(iPS.getUntrackedParameter<bool>("allModules")),
        collectPaths_(iPS.getUntrackedParameter<bool>("collectPaths")) {
    registry.watchPostServicesConstruction([this]() {
      report("postServicesConstruction");
      reportJson("postServicesConstruction");
    });
    registry.watchBeginProcessing([this]() {
      report("beginProcessing");
      reportJson("beginProcessing");
    });
    registry.watchPostEndJob([this]() {
      report("postEndJob");
      reportJson("postEndJob");
    });

    // These signals lead to a printout for each module, source, and ESModule
    if (allModules_) {
      registry.watchPostModuleConstruction([this](edm::ModuleDescription const& module) {
        report("postModuleConstruction", module.moduleLabel(), module.moduleName());
        reportJson("postModuleConstruction", module.moduleLabel(), module.moduleName());
      });
      registry.watchPostSourceConstruction([this](edm::ModuleDescription const& module) {
        report("postSourceConstruction", module.moduleLabel(), module.moduleName());
        reportJson("postSourceConstruction", module.moduleLabel(), module.moduleName());
      });
      registry.watchPostESModuleConstruction([this](edm::eventsetup::ComponentDescription const& description) {
        report("postESModuleConstruction", description.label_, description.type_);
        reportJson("postESModuleConstruction", description.label_, description.type_);
      });
    }
  }

  void MemoryMappedFilesReport::reportJson(std::string const& signalName,
                                           std::optional<std::string> const& moduleLabel,
                                           std::optional<std::string> const& moduleType) const {
    auto const smapsOrNone = readProcSmaps(collectPaths_);
    if (not smapsOrNone) {
      return;
    }

    auto const& smaps = *smapsOrNone;
    auto const soIndex = static_cast<unsigned int>(SmapsSection::kSharedObject);
    json output{{"signal", signalName},
                {"vsizeKB", smaps.sectionVSize_[soIndex]},
                {"executableSizeKB", smaps.sectionExecutableSize_[soIndex]},
                {"rssKB", smaps.sectionRss_[soIndex]},
                {"pssKB", smaps.sectionPss_[soIndex]}};
    if (moduleLabel) {
      output["moduleLabel"] = *moduleLabel;
    }
    if (moduleType) {
      output["moduleType"] = *moduleType;
    }
    if (collectPaths_) {
      output["paths"] = json::object();
      for (auto const& path : smaps.paths) {
        output["paths"][path.path] = {{"vsizeKB", path.vsizeKB_},
                                      {"rssKB", path.rssKB_},
                                      {"pssKB", path.pssKB_},
                                      {"executableSizeKB", path.executableSizeKB_}};
      }
    }

    std::string fileName = signalName;
    std::replace(fileName.begin(), fileName.end(), ' ', '_');
    fileName.erase(std::remove(fileName.begin(), fileName.end(), '\"'), fileName.end());
    fileName += ".json";
    std::ofstream file(fileName);
    if (not file) {
      edm::LogWarning("MemoryMappedFilesReport") << "Failed to open file " << fileName << " for writing";
      return;
    }
    file << output.dump() << "\n";
  }

  void MemoryMappedFilesReport::report(std::string const& signalName,
                                       std::optional<std::string> const& moduleLabel,
                                       std::optional<std::string> const& moduleType) const {
    auto const smapsOrNone = readProcSmaps(collectPaths_);
    if (not smapsOrNone) {
      edm::LogAbsolute("MemoryMappedFilesReport")
          << "MemoryMappedFilesReport " << signalName << ": failed to read /proc/self/smaps";
      return;
    }
    auto const& smaps = *smapsOrNone;
    auto const soIndex = static_cast<unsigned int>(SmapsSection::kSharedObject);
    edm::LogAbsolute report("MemoryMappedFilesReport");
    report << "MemoryMappedFilesReport " << signalName;
    if (moduleLabel) {
      report << " moduleLabel=\"" << *moduleLabel << "\"";
    }
    if (moduleType) {
      report << " moduleType=\"" << *moduleType << "\"";
    }
    report << ":";
    if (collectPaths_) {
      report << " paths=" << smaps.paths.size();
    }
    std::string msg = std::format("VSIZE {} kB (executable {} kB) RSS {} kB PSS {} kB",
                                  smaps.sectionVSize_[soIndex],
                                  smaps.sectionExecutableSize_[soIndex],
                                  smaps.sectionRss_[soIndex],
                                  smaps.sectionPss_[soIndex]);
    report << " " << msg;
    if (collectPaths_) {
      std::string fileName = signalName;
      std::replace(fileName.begin(), fileName.end(), ' ', '_');
      fileName.erase(std::remove(fileName.begin(), fileName.end(), '\"'), fileName.end());
      fileName += ".txt";
      std::ofstream file(fileName);
      if (not file) {
        edm::LogWarning("MemoryMappedFilesReport") << "Failed to open file " << fileName << " for writing";
        return;
      }
      file << "MemoryMappedFilesReport " << signalName;
      if (moduleLabel) {
        file << " moduleLabel=\"" << *moduleLabel << "\"";
      }
      if (moduleType) {
        file << " moduleType=\"" << *moduleType << "\"";
      }
      file << ": paths=" << smaps.paths.size() << " " << msg << "\n";

      auto paths = smaps.paths;
      std::sort(paths.begin(), paths.end(), [](auto const& lhs, auto const& rhs) { return lhs.rssKB_ > rhs.rssKB_; });
      for (auto const& path : paths) {
        std::string msg = std::format("path {} VSIZE {} kB RSS {} kB PSS {} kB executableSize {} kB",
                                      path.path,
                                      path.vsizeKB_,
                                      path.rssKB_,
                                      path.pssKB_,
                                      path.executableSizeKB_);
        file << msg << "\n";
      }
    }
  }

  void MemoryMappedFilesReport::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription description;
    description.addUntracked<bool>("collectPaths", false)
        ->setComment(
            "If true the memory used by each individual memory mapped file path is written to a text file (in the "
            "current working "
            "directory) at postServicesConstruction, beginProcessing and postEndJob.");
    description.addUntracked<bool>("allModules", false)
        ->setComment(
            "If true the memory report will be printed after the construction of each module, source, and ESModule "
            "with only the sum of all paths.");
    descriptions.add("MemoryMappedFilesReport", description);
  }

}  // namespace  edm::service

using edm::service::MemoryMappedFilesReport;
DEFINE_FWK_SERVICE(MemoryMappedFilesReport);
