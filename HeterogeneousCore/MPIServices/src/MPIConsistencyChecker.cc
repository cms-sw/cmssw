// -*- C++ -*-
#include <algorithm>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataFormats/Provenance/interface/BranchType.h"
#include "DataFormats/Provenance/interface/ModuleDescription.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/ServiceRegistry/interface/ModuleConsumesInfo.h"
#include "FWCore/ServiceRegistry/interface/PathsAndConsumesOfModulesBase.h"
#include "FWCore/ServiceRegistry/interface/ProcessContext.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/ProductKindOfType.h"
#include "FWCore/Utilities/interface/TypeID.h"
#include "HeterogeneousCore/MPIServices/interface/MPIConsistencyChecker.h"

MPIConsistencyChecker::MPIConsistencyChecker(edm::ParameterSet const&, edm::ActivityRegistry& registry) {
  registry.watchLookupInitializationComplete(this, &MPIConsistencyChecker::checkDeviceProductConsumers);
}

void MPIConsistencyChecker::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  descriptions.add("MPIConsistencyChecker", desc);
  descriptions.setComment("This service records and validates MPI sender and receiver module information.");
}

void MPIConsistencyChecker::required() {
  edm::Service<MPIConsistencyChecker> service;
  if (not service.isAvailable()) {
    throw cms::Exception("Configuration") << R"(The MPIConsistencyChecker is required by this module.
Please add it to the configuration, for example via

process.load("HeterogeneousCore.MPIServices.MPIConsistencyChecker_cfi")
)";
  }
}

void MPIConsistencyChecker::recordMPIModuleInfo(bool is_sender,
                                                std::string const& module_label,
                                                std::string const& upstream_label,
                                                int instance,
                                                std::vector<std::string> const& product_types) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  modules_info_.push_back(MPIModuleInfo{is_sender, instance, module_label, product_types});
  module_upstream_labels_.push_back(upstream_label);
}

void MPIConsistencyChecker::recordReceivedProducts(std::string const& module_label,
                                                   std::vector<std::pair<std::string, edm::TypeID>> products) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  received_products_[module_label] = std::move(products);
}

namespace {
  // One entry of an EDAlias: the module it points to, and which of its data
  // products it covers.
  struct AliasEntry {
    std::string module_label;
    std::string type;
    std::string from_instance;
    std::string to_instance;
  };

  // A product instance parameter of an EDAlias entry, or "*" when the entry
  // does not set it
  std::string aliasParameter(edm::ParameterSet const& entry, std::string const& name) {
    return entry.existsAs<std::string>(name) ? entry.getParameter<std::string>(name) : "*";
  }

  // Read the EDAliases of the process from its configuration.
  std::unordered_map<std::string, std::vector<AliasEntry>> readAliases(edm::ParameterSet const& process_pset) {
    std::unordered_map<std::string, std::vector<AliasEntry>> aliases;
    if (not process_pset.existsAs<std::vector<std::string>>("@all_aliases")) {
      return aliases;
    }
    for (auto const& alias : process_pset.getParameter<std::vector<std::string>>("@all_aliases")) {
      auto const& alias_pset = process_pset.getParameterSet(alias);
      for (auto const& module_label : alias_pset.getParameterNamesForType<std::vector<edm::ParameterSet>>()) {
        for (auto const& entry : alias_pset.getParameter<std::vector<edm::ParameterSet>>(module_label)) {
          aliases[alias].push_back(AliasEntry{module_label,
                                              entry.getParameter<std::string>("type"),
                                              aliasParameter(entry, "fromProductInstance"),
                                              aliasParameter(entry, "toProductInstance")});
        }
      }
    }
    return aliases;
  }
}  // namespace

void MPIConsistencyChecker::checkDeviceProductConsumers(edm::PathsAndConsumesOfModulesBase const& paths_and_consumes,
                                                        edm::ProcessContext const& process_context) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  if (received_products_.empty()) {
    return;
  }

  // EDAliases are not modules, so the consumes information gives their labels
  // and not the modules they point to. Resolve them from the configuration.
  auto const aliases = readAliases(edm::getParameterSet(process_context.parameterSetID()));

  // Whether the receiver `receiver` puts a data product under the product
  // instance `instance`, where "*" stands for any product instance, and of the
  // type `type` unless `type` is null.
  auto receives = [this](std::string const& receiver, std::string const& instance, edm::TypeID const* type) {
    auto const& products = received_products_.at(receiver);
    return std::any_of(products.begin(), products.end(), [&](auto const& product) {
      return (instance == "*" or product.first == instance) and (type == nullptr or product.second == *type);
    });
  };

  std::vector<std::string> errors;
  for (edm::ModuleDescription const* consumer : paths_and_consumes.allModules()) {
    for (edm::ModuleConsumesInfo const& info : paths_and_consumes.moduleConsumesInfos(consumer->id())) {
      // Only the device products that the consumer reads from the current process.
      if (info.branchType() != edm::InEvent or info.kindOfType() != edm::PRODUCT_TYPE or info.skipCurrentProcess() or
          (not info.process().empty() and info.process() != process_context.processName()) or
          not info.type().className().starts_with("edm::DeviceProduct<")) {
        continue;
      }

      std::string const label{info.label()};
      std::string const instance{info.instance()};

      // The receivers that the consumer reads from, either directly or
      // through an EDAlias. If the EDAlias also points to a module that is
      // not a receiver, the product may come from that module, so skip it.
      std::vector<std::string> receivers;
      bool const through_alias = not received_products_.contains(label);
      bool received = false;
      // whether a receiver puts another data product under the consumed product instance
      bool instance_received = false;
      bool other_module = false;
      if (not through_alias) {
        receivers.push_back(label);
        received = receives(label, instance, &info.type());
        instance_received = receives(label, instance, nullptr);
      } else if (auto alias = aliases.find(label); alias != aliases.end()) {
        for (AliasEntry const& entry : alias->second) {
          // skip the entries that do not cover the consumed product instance
          bool const to_any = entry.to_instance == "*";
          if (not(entry.to_instance == instance or
                  (to_any and (entry.from_instance == "*" or entry.from_instance == instance)))) {
            continue;
          }
          // The splitter writes the host type in the entries onto a receiver
          // when the device product has no serialiser, so the type decides
          // only whether the entry provides the consumed data product, and
          // not whether the check covers the receiver.
          bool const type_matches = entry.type == "*" or entry.type == info.type().friendlyClassName();
          if (not received_products_.contains(entry.module_label)) {
            other_module = other_module or type_matches;
            continue;
          }
          if (std::find(receivers.begin(), receivers.end(), entry.module_label) == receivers.end()) {
            receivers.push_back(entry.module_label);
          }
          // the product instance in the receiver
          std::string const& from_instance = to_any ? instance : entry.from_instance;
          received = received or (type_matches and receives(entry.module_label, from_instance, &info.type()));
          instance_received = instance_received or receives(entry.module_label, from_instance, nullptr);
        }
      }
      // Report only the data products that arrive from the other process in
      // another form, for example as a host product because no Alpaka
      // serialiser exists for the device product. A data product that no
      // receiver puts under the consumed product instance may be missing in the
      // original configuration as well, and the consumer may tolerate that.
      if (receivers.empty() or received or other_module or not instance_received) {
        continue;
      }

      std::ostringstream error;
      error << "The module '" << consumer->moduleLabel() << "' (" << consumer->moduleName() << ") consumes '"
            << info.type().className() << "' from the " << (through_alias ? "EDAlias" : "module") << " '" << label
            << "' with the product instance '" << instance
            << "'. The data product comes from another process through the MPIReceiverPortable modules:";
      for (auto const& receiver : receivers) {
        error << "\n      '" << receiver << "', which receives only:";
        for (auto const& product : received_products_.at(receiver)) {
          error << "\n        '" << product.second.className() << "' with the product instance '" << product.first
                << "'";
        }
      }
      errors.push_back(error.str());
    }
  }

  if (not errors.empty()) {
    edm::Exception exception(edm::errors::Configuration);
    exception << "Some modules consume device products that the MPI receivers do not receive:";
    for (auto const& error : errors) {
      exception << "\n  - " << error;
    }
    exception << "\nMPISenderPortable and MPIReceiverPortable move a device product only if an Alpaka serialiser is "
                 "registered for its type. Register one with DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN, or keep the "
                 "producer and its consumers in the same process.";
    throw exception;
  }
}

void MPIConsistencyChecker::getSerializedMPIModuleInfo(std::vector<char>& buffer, std::string const& origin_name) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  auto const& modules = mpi_paths_mappings_[origin_name];
  TBufferFile buf(TBuffer::kWrite);

  TClass* cls = TClass::GetClass<std::vector<MPIModuleInfo>>();

  if (!cls) {
    throw cms::Exception("MPIConsistencyChecker") << "Failed to get TClass for std::vector<MPIModuleInfo>";
  }

  // We use const_cast here because TBufferFile::Streamer requires a non-const pointer, even though it does not modify the vector.
  cls->Streamer(const_cast<std::vector<MPIModuleInfo>*>(&modules), buf);

  buffer.resize(buf.Length());
  std::memcpy(buffer.data(), buf.Buffer(), buf.Length());
}

void MPIConsistencyChecker::deserializeMPIModuleInfo(std::vector<char> const& buffer,
                                                     std::vector<MPIModuleInfo>& info) {
  // We use const_cast here because TBufferFile::Streamer requires a non-const pointer, even though it does not modify the buffer.
  TBufferFile buf(TBuffer::kRead, buffer.size(), const_cast<char*>(buffer.data()), false);
  TClass* cls = TClass::GetClass<std::vector<MPIModuleInfo>>();

  if (!cls) {
    throw cms::Exception("MPIConsistencyChecker") << "Failed to get TClass for std::vector<MPIModuleInfo>";
  }

  cls->Streamer(&info, buf);
}

void MPIConsistencyChecker::registerMPIPathOrigin(std::string const& origin_name) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  mpi_paths_mappings_.try_emplace(origin_name);
}

void MPIConsistencyChecker::reconstructMPIPaths() {
  std::call_once(paths_reconstructed_flag_, [&]() {
    std::lock_guard<std::mutex> lock(modules_info_mutex_);
    std::unordered_map<std::string, size_t> module_by_label;
    for (size_t i = 0; i < modules_info_.size(); ++i) {
      module_by_label.emplace(modules_info_[i].module_label, i);
    }

    std::vector<std::pair<std::string, size_t>> module_paths(modules_info_.size());
    for (size_t i = 0; i < modules_info_.size(); ++i) {
      std::string origin = module_upstream_labels_[i];
      size_t distance = 0;
      std::vector<bool> visited(modules_info_.size(), false);

      while (not mpi_paths_mappings_.count(origin)) {
        auto module = module_by_label.find(origin);
        if (module == module_by_label.end() || visited[module->second]) {
          throw cms::Exception("MPIConsistencyChecker")
              << "Could not assign MPI module " << modules_info_[i].module_label << " to any MPI path";
        }
        visited[module->second] = true;
        origin = module_upstream_labels_[module->second];
        ++distance;
      }
      module_paths[i] = {origin, distance};
    }

    for (auto& path : mpi_paths_mappings_) {
      std::vector<size_t> indices;
      for (size_t i = 0; i < module_paths.size(); ++i) {
        if (module_paths[i].first == path.first) {
          indices.push_back(i);
        }
      }
      std::stable_sort(indices.begin(), indices.end(), [&](size_t left, size_t right) {
        return module_paths[left].second < module_paths[right].second;
      });
      for (auto index : indices) {
        path.second.push_back(modules_info_[index]);
      }
    }
  });
}

void MPIConsistencyChecker::compareMPIModules(std::vector<MPIModuleInfo> const& other,
                                              std::string const& origin_name,
                                              std::string const& other_process_name,
                                              std::string const& this_process_name) {
  std::lock_guard<std::mutex> lock(modules_info_mutex_);
  auto const& local_modules = mpi_paths_mappings_[origin_name];

  // print the local and remote modules info for debugging
  LogDebug("MPIConsistencyChecker") << "Local MPI modules info: ";
  for (auto const& module : local_modules) {
    LogDebug("MPIConsistencyChecker") << "  is_sender: " << module.is_sender << ", instance: " << module.instance
                                      << ", product_types: ";
    for (auto const& type : module.product_types) {
      LogDebug("MPIConsistencyChecker") << "    " << type;
    }
  }
  LogDebug("MPIConsistencyChecker") << "Remote MPI modules info: ";
  for (auto const& module : other) {
    LogDebug("MPIConsistencyChecker") << "  is_sender: " << module.is_sender << ", instance: " << module.instance
                                      << ", product_types: ";
    for (auto const& type : module.product_types) {
      LogDebug("MPIConsistencyChecker") << "    " << type;
    }
  }

  std::vector<std::string> errors;
  if (local_modules.size() != other.size()) {
    std::ostringstream error;
    error << "Mismatch in number of MPI modules between process " << this_process_name << " and process "
          << other_process_name << ": " << local_modules.size() << " vs " << other.size();
    errors.push_back(error.str());
  }
  for (auto const& local_module : local_modules) {
    auto it = std::find_if(other.begin(), other.end(), [&](MPIModuleInfo const& remote_module) {
      return remote_module.is_sender != local_module.is_sender && remote_module.instance == local_module.instance;
    });
    if (it == other.end()) {
      std::ostringstream error;
      error << "No matching sender/receiver found in process " << other_process_name << " for MPI module instance "
            << local_module.instance << " label " << local_module.module_label << " in process " << this_process_name;
      errors.push_back(error.str());
      continue;
    }
    if (local_module.product_types.size() != it->product_types.size()) {
      std::ostringstream error;
      error << "Mismatch in number of product types between sender module " << local_module.instance << " label "
            << local_module.module_label << " in process " << this_process_name << " and receiver module "
            << it->instance << " in process " << other_process_name << ": " << local_module.product_types.size()
            << " vs " << it->product_types.size();
      errors.push_back(error.str());
      continue;
    }
    for (size_t i = 0; i < local_module.product_types.size(); ++i) {
      if (local_module.product_types[i] != it->product_types[i]) {
        std::ostringstream error;
        error << "Mismatch in product type at index " << i << " between sender module " << local_module.instance
              << " label " << local_module.module_label << " in process " << this_process_name << " ("
              << local_module.product_types[i] << ") and receiver module " << it->instance << " label "
              << it->module_label << " in process " << other_process_name << " (" << it->product_types[i] << ")";
        errors.push_back(error.str());
      }
    }
  }
  if (not errors.empty()) {
    cms::Exception exception("MPIConsistencyChecker");
    exception << "Found " << errors.size() << " MPI consistency error(s):";
    for (auto const& error : errors) {
      exception << "\n  - " << error;
    }
    throw exception;
  }
}
