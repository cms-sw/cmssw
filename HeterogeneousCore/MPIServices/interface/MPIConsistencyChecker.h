#ifndef HeterogeneousCore_MPIServices_interface_MPIConsistencyChecker_h
#define HeterogeneousCore_MPIServices_interface_MPIConsistencyChecker_h

#include <mutex>
#include <string>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

// ROOT headers
#include <TBufferFile.h>
#include <TClass.h>
#include <Rtypes.h>

#include "FWCore/ParameterSet/interface/ParameterSetfwd.h"
#include "FWCore/Utilities/interface/TypeID.h"

namespace edm {
  class ActivityRegistry;
  class PathsAndConsumesOfModulesBase;
  class ProcessContext;
}  // namespace edm

struct MPIModuleInfo {
  bool is_sender;
  int instance;
  std::string module_label;
  std::vector<std::string> product_types;
};

class MPIConsistencyChecker {
public:
  MPIConsistencyChecker(edm::ParameterSet const& config, edm::ActivityRegistry& registry);

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  static void required();

  void recordMPIModuleInfo(bool is_sender,
                           std::string const& module_label,
                           std::string const& upstream_label,
                           int instance,
                           std::vector<std::string> const& product_types);
  // Record the data products that an MPIReceiverPortable puts in the Event, as
  // pairs of product instance and type
  void recordReceivedProducts(std::string const& module_label,
                              std::vector<std::pair<std::string, edm::TypeID>> products);
  void registerMPIPathOrigin(std::string const& controller_or_source_name);
  void reconstructMPIPaths();
  void getSerializedMPIModuleInfo(std::vector<char>& buffer, std::string const& origin_name);
  void deserializeMPIModuleInfo(std::vector<char> const& buffer, std::vector<MPIModuleInfo>& info);
  void compareMPIModules(std::vector<MPIModuleInfo> const& other,
                         std::string const& origin_name,
                         std::string const& other_process_name,
                         std::string const& this_process_name);

private:
  // Throw if a module consumes a device product from an MPIReceiverPortable
  // that receives the data product only in another form under the same product
  // instance, for example as a host product because no Alpaka serialiser exists
  // for its type.
  void checkDeviceProductConsumers(edm::PathsAndConsumesOfModulesBase const& paths_and_consumes,
                                   edm::ProcessContext const& process_context);

  std::once_flag paths_reconstructed_flag_;
  std::vector<MPIModuleInfo> modules_info_;
  std::vector<std::string> module_upstream_labels_;
  std::mutex modules_info_mutex_;
  std::unordered_map<std::string, std::vector<MPIModuleInfo>> mpi_paths_mappings_;
  // {MPIReceiverPortable label: [(product instance, type)]}
  std::unordered_map<std::string, std::vector<std::pair<std::string, edm::TypeID>>> received_products_;
};

#endif  // HeterogeneousCore_MPIServices_interface_MPIConsistencyChecker_h
