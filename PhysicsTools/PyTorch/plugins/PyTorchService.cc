#include <ATen/Context.h>

#include "FWCore/AbstractServices/interface/ResourceInformation.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/ServiceRegistry/interface/GlobalContext.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"
#include "PhysicsTools/PyTorch/interface/TorchInterface.h"

class PyTorchService {
public:
  PyTorchService(const edm::ParameterSet& config, edm::ActivityRegistry& registry) {
    registry.watchPreallocate(this, &PyTorchService::preallocate);
  };
  ~PyTorchService() = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    descriptions.add("PyTorchService", desc);
    descriptions.setComment(
        "Disable internal PyTorch threading model. "
        "When running on AMD GPUs, select rocBLAS as the PyTorch BLAS backend.");
  }

  void preallocate(edm::service::SystemBounds const&) {
    edm::LogInfo("PyTorchService") << "Disabling PyTorch internal threading model. "
                                      "All CPU based operations will run single-threaded.";
    at::set_num_threads(1);
    at::set_num_interop_threads(1);

    // When AMD GPUs are used, select rocBLAS instead of hipBLASLt for the matrix multiplications on the GPU:
    // PyTorch keeps one hipBLASLt handle, with its own GPU memory, for each pair of host thread and HIP stream,
    // which with many concurrent streams can use most of the GPU memory; rocBLAS uses one handle per host thread.
    // On ROCm, at::BlasBackend::Cublas selects rocBLAS.
    edm::Service<edm::ResourceInformation> resourceInformation;
    if (resourceInformation.isAvailable() and resourceInformation->hasGpuAMD()) {
      at::globalContext().setBlasPreferredBackend(at::BlasBackend::Cublas);
      edm::LogInfo("PyTorchService") << "Running on AMD GPUs: select rocBLAS as the PyTorch BLAS backend.";
    }
  }
};

DEFINE_FWK_SERVICE(PyTorchService);
