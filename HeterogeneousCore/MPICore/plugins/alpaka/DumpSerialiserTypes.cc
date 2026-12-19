// C++ include files
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

// JSON headers
#include <nlohmann/json.hpp>

// CMSSW
#include "FWCore/Framework/interface/global/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/PluginManager/interface/PluginInfo.h"
#include "FWCore/PluginManager/interface/PluginManager.h"
#include "FWCore/Reflection/interface/TypeWithDict.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/modulePrevalidate.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserFactoryDevice.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // Writes to a JSON file the Alpaka serialisers that are registered for the
  // backend of the module, so that edmMpiSplitConfig can learn which types
  // MPISenderPortable and MPIReceiverPortable can send.
  //
  // Each key is the C++ type of the products that a serialiser handles on this
  // backend, and each value lists the names under which the serialiser is
  // registered. For example, on serial_sync
  //
  //   "PortableHostCollection<portabletest::TestSoALayout<128,false> >": [
  //     "22PortableHostCollectionIN12portabletest13TestSoALayoutILm128ELb0EEEE",
  //     "alpaka_serial_sync::portabletest::TestDeviceCollection"
  //   ]
  //
  // One name is the mangled host type, which is the same on every backend. The
  // other name is the device type as a configuration writes it. On the CUDA and
  // ROCm backends, the key is the edm::DeviceProduct of the device type, and the
  // other name is the mangled device type instead. The module runs on one of
  // these backends when the machine has a GPU and the configuration does not
  // choose another backend. The order of the names is not guaranteed.
  class DumpSerialiserTypes : public edm::global::EDAnalyzer<> {
  public:
    explicit DumpSerialiserTypes(edm::ParameterSet const& config)
        : outputFile_(config.getParameter<std::string>("outputFile")) {}

    void analyze(edm::StreamID, edm::Event const&, edm::EventSetup const&) const override {}

    void endJob() override {
      auto const& factory = *ngt::SerialiserFactoryDevice::get();
      auto& pluginManager = *edmplugin::PluginManager::get();
      auto const& categories = pluginManager.categoryToInfos();
      auto const category = categories.find(factory.category());
      if (category == categories.end()) {
        throw edm::Exception(edm::errors::NotFound)
            << "No Alpaka serialiser is registered for the backend " << EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE);
      }

      nlohmann::json serialisers = nlohmann::json::object();
      std::set<std::string> names;
      for (edmplugin::PluginInfo const& info : category->second) {
        // The same plugin is listed once for each plugin cache that registers
        // it, e.g. for both the local area and the release.
        if (not names.insert(info.name_).second) {
          continue;
        }
        // Skip the "poisoned" plugins. Otherwise tryToCreate() will throw with them.
        if (pluginManager.loadableFor(factory.category(), info.name_).parent_path().filename() == "poisoned") {
          continue;
        }
        // Creating a serialiser is enough to know which type it handles. Group
        // the names of each serialiser by that type.
        auto const serialiser = factory.tryToCreate(info.name_);
        if (serialiser) {
          serialisers[edm::TypeWithDict(serialiser->productTypeID()).name()].push_back(info.name_);
        }
      }

      std::ofstream file(outputFile_);
      if (not file) {
        throw edm::Exception(edm::errors::FileOpenError) << "Cannot open the output file " << outputFile_;
      }
      file << serialisers.dump(2) << '\n';
    }

    static void prevalidate(edm::ConfigurationDescriptions& descriptions) {
      edm::global::EDAnalyzer<>::prevalidate(descriptions);
      cms::alpakatools::modulePrevalidate(descriptions);
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.setComment(
          "At the end of the job, this module writes the Alpaka serialisers of its backend to a JSON file. Each key "
          "is the C++ type of the products that a serialiser handles, as written on this backend. Each value lists "
          "the names under which the serialiser is registered.");
      desc.add<std::string>("outputFile", "serialiser_types.json");
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    std::string const outputFile_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(DumpSerialiserTypes);
