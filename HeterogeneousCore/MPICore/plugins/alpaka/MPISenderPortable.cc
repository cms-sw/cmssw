// C++ include files
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <TBufferFile.h>
#include <TClass.h>
#include <TDictAttributeMap.h>
#include <alpaka/alpaka.hpp>
#include <mpi.h>

// CMSSW include files
#include "DataFormats/AlpakaCommon/interface/alpaka/EDMetadata.h"
#include "DataFormats/Common/interface/PathStateToken.h"
#include "DataFormats/Provenance/interface/BranchID.h"
#include "DataFormats/Provenance/interface/BranchType.h"
#include "DataFormats/Provenance/interface/ProductDescription.h"
#include "FWCore/Concurrency/interface/Async.h"
#include "FWCore/Concurrency/interface/WaitingTaskWithArenaHolder.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/WrapperBaseHandle.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Reflection/interface/TypeWithDict.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TypeID.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ProducerBase.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/chooseDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/MPICore/interface/MPIChannel.h"
#include "HeterogeneousCore/MPICore/interface/MPIToken.h"
#include "HeterogeneousCore/MPICore/interface/MutableOnceFlag.h"
#include "HeterogeneousCore/MPIServices/interface/MPIConsistencyChecker.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/AnyBuffer.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/ReaderBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/SerialiserFactory.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/ReaderBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserFactoryDevice.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // Inherit from ProducerBase. This is so we have access to the EDMetadata,
  // which we need for synchronization
  class MPISenderPortable
      : public ProducerBase<edm::stream::EDProducer, edm::ExternalWork, edm::GlobalCache<MutableOnceFlag>> {
  public:
    MPISenderPortable(edm::ParameterSet const& config, MutableOnceFlag const* cache)
        : ProducerBase<edm::stream::EDProducer, edm::ExternalWork, edm::GlobalCache<MutableOnceFlag>>(config),
          upstream_(consumes<MPIToken>(config.getParameter<edm::InputTag>("upstream"))),
          token_(this->producesCollector().template produces<MPIToken>()),
          activity_(config.getParameter<edm::InputTag>("activity")),
          instance_(config.getParameter<int32_t>("instance")) {
      // instance 0 is reserved for the MPIController / MPISource pair instance
      // values greater than 255 may not fit in the MPI tag
      if (instance_ < 1 or instance_ > 255) {
        throw cms::Exception("InvalidValue")
            << "Invalid MPISenderPortable instance value, please use a value between 1 and 255";
      }

      if (not activity_.label().empty()) {
        activityToken_ = consumes<edm::PathStateToken>(activity_);
      }

      auto const& products = config.getParameter<std::vector<edm::ParameterSet>>("products");
      products_.reserve(products.size());
      for (auto const& product : products) {
        auto const& type = product.getParameter<std::string>("type");
        auto const& name = product.getParameter<edm::InputTag>("name");

        Entry entry;
        entry.typeName = type;

        // Lookup the right serialiser. In order of preference:
        // SerialiserFactoryDevice, SerialiserFactory, ROOT Serialisation.
        //
        // If type contains "ALPAKA_ACCELERATOR_NAMESPACE::", then this product
        // is a device product. Types without this placeholder are resolved as
        // host or ROOT types.
        static std::string const kAlpakaNamespacePlaceholder = "ALPAKA_ACCELERATOR_NAMESPACE::";
        static std::string const kAlpakaNamespace = std::string(EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE)) + "::";

        // Name with "ALPAKA_ACCELERATOR_NAMESPACE::" replaced by this backend's
        // namespace. This will be used to look up the portable serialiser of a
        // device type.
        std::string deviceTypeName = type;

        bool isDeviceType = false;
        for (size_t pos = deviceTypeName.find(kAlpakaNamespacePlaceholder); pos != std::string::npos;
             pos = deviceTypeName.find(kAlpakaNamespacePlaceholder, pos + kAlpakaNamespace.size())) {
          deviceTypeName.replace(pos, kAlpakaNamespacePlaceholder.size(), kAlpakaNamespace);
          isDeviceType = true;
        }

        // Name with "ALPAKA_ACCELERATOR_NAMESPACE::" removed. This will be used
        // to look up the serialiser of a host type or a ROOT dictionary.
        std::string bareType = type;

        for (size_t pos = bareType.find(kAlpakaNamespacePlaceholder); pos != std::string::npos;
             pos = bareType.find(kAlpakaNamespacePlaceholder, pos)) {
          bareType.erase(pos, kAlpakaNamespacePlaceholder.size());
        }

        std::unique_ptr<ngt::SerialiserBase> portableSerialiser;
        if (isDeviceType) {
          // Check 1: Use the mangled typeid of the resolved device type (e.g.
          // "alpaka_cuda_async::sistrip::SiStripClusterDevice") to look up a
          // portable serialiser.
          LogDebug("MPISenderPortable") << "looking for portable serialiser for device type \"" << type << "\"";
          edm::TypeWithDict const deviceTypeTwd = edm::TypeWithDict::byName(deviceTypeName);
          if (bool(deviceTypeTwd)) {
            portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(deviceTypeTwd.typeInfo().name());
          }
          if (!portableSerialiser) {
            // Try directly with the type name
            portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(deviceTypeName);
          }
        }

        if (portableSerialiser) {
          LogDebug("MPISenderPortable") << "found portable serialiser for device type \"" << type << "\"";
          // Get the edm::TypeID type from the serialiser, which we will later
          // need to construct the edm::Handle where we will put the product we get
          // from the event. This typeID is the product type wrapped in
          // edm::DeviceProduct, and includes the alpaka device.
          edm::TypeID typeID{portableSerialiser->productTypeID()};
          entry.typeID = typeID;
          entry.name = name;
          entry.portableSerialiser = std::move(portableSerialiser);
          entry.deviceProduct = true;

          LogDebug("MPISenderPortable") << "send device type \"" << typeID << "\" (" << type << "), label \""
                                        << name.label() << "\" instance \"" << name.instance()
                                        << "\" over MPI channel instance " << instance_;

          products_.emplace_back(std::move(entry));
          continue;
        }

        // Check 2: Lookup a portable serialiser, which provides a reader for
        // its host type, or else a host serialiser registered in the host
        // SerialiserFactory.
        edm::TypeWithDict twd = edm::TypeWithDict::byName(bareType);
        std::unique_ptr<::ngt::SerialiserBase> hostSerialiser;

        LogDebug("MPISenderPortable") << "looking for serialiser for host type \"" << type << "\"";
        if (bool(twd)) {
          portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(twd.typeInfo().name());
          if (not portableSerialiser) {
            hostSerialiser = ::ngt::SerialiserFactory::get()->tryToCreate(twd.typeInfo().name());
          }
        }
        if (portableSerialiser or hostSerialiser) {
          LogDebug("MPISenderPortable") << "found serialiser for host type \"" << type << "\"";
          entry.typeID = edm::TypeID{twd.typeInfo()};
          entry.token = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, name);
          if (portableSerialiser) {
            entry.portableSerialiser = std::move(portableSerialiser);
          } else {
            entry.hostSerialiser = std::move(hostSerialiser);
          }

          LogDebug("MPISenderPortable") << "send host type \"" << entry.typeID << "\" (" << type << "), label \""
                                        << name.label() << "\" instance \"" << name.instance()
                                        << "\" over MPI channel instance " << instance_;

          products_.emplace_back(std::move(entry));
          continue;
        }

        // Check 3: Fall back to ROOT serialisation, if a ROOT dictionary is
        // found for this type
        edm::TypeWithDict wrappedTwd = edm::TypeWithDict::byName("edm::Wrapper<" + bareType + ">");
        LogDebug("MPISenderPortable") << "looking for ROOT serialisation of type \"" << type << "\"";
        if (!twd || !wrappedTwd.getClass()) {
          throw cms::Exception("MPISenderPortable")
              << "No serialisation mechanism (device or host TrivialSerialisation, or ROOT dictionaries) found for "
                 "type '"
              << type
              << "'. Either register a serialiser via DEFINE_TRIVIAL_SERIALISER_PLUGIN or "
                 "DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN, or make sure a ROOT dictionary exists for this type.";
        }
        // Check if the type is transient. If it is, it cannot be serialised
        // with ROOT.
        TDictAttributeMap* attributes = wrappedTwd.getClass()->GetAttributeMap();
        if (attributes and attributes->HasKey("persistent") and
            std::strcmp(attributes->GetPropertyAsString("persistent"), "false") == 0) {
          // persistent = false -> transient = true
          throw cms::Exception("MPISenderPortable")
              << "Type '" << type
              << "' is transient (persistent = \"false\"), so it cannot be serialised with ROOT. "
                 "Please register a serialiser via DEFINE_TRIVIAL_SERIALISER_PLUGIN or "
                 "DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN.";
        }
        LogDebug("MPISenderPortable") << "found ROOT dictionary for type \"" << type << "\"";

        entry.typeID = edm::TypeID{twd.typeInfo()};
        entry.token = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, name);
        entry.wrappedType = wrappedTwd;

        LogDebug("MPISenderPortable") << "send ROOT type \"" << entry.typeID << "\" (" << type << "), label \""
                                      << name.label() << "\" instance \"" << name.instance()
                                      << "\" over MPI channel instance " << instance_;

        products_.emplace_back(std::move(entry));
      }

      // If a device product (or its EDAlias) is the implicit copy of a host
      // product, registered as a transform, send the host product instead
      this->callWhenNewProductsRegistered([this](edm::ProductDescription const& description) {
        if (description.branchType() != edm::InEvent) {
          return;
        }
        if (description.isTransform()) {
          transforms_.emplace(description.branchID(),
                              edm::InputTag(description.moduleLabel(), description.productInstanceName()));
        }
        auto original = transforms_.find(description.originalBranchID());
        for (auto& entry : products_) {
          if (not entry.deviceProduct or not entry.token.isUninitialized() or
              description.unwrappedTypeID() != entry.typeID or description.moduleLabel() != entry.name.label() or
              description.productInstanceName() != entry.name.instance() or
              not processMatches(entry.name.process(), description)) {
            continue;
          }
          if (original != transforms_.end()) {
            entry.typeID = edm::TypeID{entry.portableSerialiser->hostProductTypeID()};
            entry.token = this->consumes(
                edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE},
                edm::InputTag(original->second.label(), original->second.instance(), entry.name.process()));
            entry.deviceProduct = false;

            LogDebug("MPISenderPortable")
                << "send the host product \"" << entry.typeID << "\" instead of its copy \""
                << description.unwrappedTypeID() << "\" on the device (" << entry.typeName << "), label \""
                << original->second.label() << "\" instance \"" << original->second.instance() << "\"";
            continue;
          }
          hasDeviceProducts_ = true;
          entry.token = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, entry.name);
        }
      });

      LogDebug("MPISenderPortable") << "configured to send " << products_.size()
                                    << " products over MPI channel instance " << instance_;

      // record information about this sender for configuration consistency check
      edm::Service<MPIConsistencyChecker> module_info_service;
      std::vector<std::string> product_types;
      product_types.reserve(products_.size());
      for (auto const& entry : products_) {
        product_types.push_back(entry.typeName);
      }
      std::string module_label = config.getParameter<std::string>("@module_label");
      std::string upstream_label = config.getParameter<edm::InputTag>("upstream").label();
      if (cache == nullptr) {
        throw cms::Exception("MPISenderPortable") << "MPISenderPortable's global cache is null";
      }
      std::call_once(cache->information_recorded_flag, [&]() {
        module_info_service->recordMPIModuleInfo(true, module_label, upstream_label, this->instance_, product_types);
      });
    }

    static std::unique_ptr<MutableOnceFlag> initializeGlobalCache(edm::ParameterSet const&) {
      return std::make_unique<MutableOnceFlag>();
    }

    static void globalEndJob(MutableOnceFlag const*) {}

    void acquire(edm::Event const& event, edm::EventSetup const&, edm::WaitingTaskWithArenaHolder holder) final {
      MPIToken const& token = event.get(upstream_);

      auto productMetadata = std::make_shared<ProductMetadataBuilder>(products_.size());
      bool isActive = true;

      if (not activity_.label().empty()) {
        edm::Handle<edm::PathStateToken> const& pathStateTokenHandle = event.getHandle(activityToken_);
        if (!pathStateTokenHandle.isValid()) {
          productMetadata->setProductCount(-1);
          isActive = false;
        }
      }

      struct DataToBeSent {
        using Regions = std::vector<std::span<const std::byte>>;
        std::vector<Regions> pendingRegions;
        // Anything we pass to runAsync needs to be copyable, so we wrap
        // rootBuffer in this struct and pass to runAsync the
        // std::make_shared<DataToBeSent>() below.
        std::unique_ptr<TBufferFile> rootBuffer;
      };
      auto toBeSent = std::make_shared<DataToBeSent>();
      toBeSent->pendingRegions.reserve(products_.size());

      // The EDMetadata the device serialisers need to access a device product T
      // from its wrapped form.
      std::shared_ptr<EDMetadata> deviceMetadata;
      if (hasDeviceProducts_) {
        deviceMetadata = std::make_shared<EDMetadata>(detail::chooseDevice(event.streamID()));
      }

      if (isActive) {
        for (auto const& entry : products_) {
          // a device product that was never registered is missing
          if (entry.token.isUninitialized()) {
            productMetadata->addMissing();
            continue;
          }
          edm::Handle<edm::WrapperBase> handle(entry.typeID.typeInfo());
          event.getByToken(entry.token, handle);

          if (handle.isValid()) {
            edm::WrapperBase const* wrapper = handle.product();
            // extract memory regions
            if (entry.deviceProduct) {
              // If the product is on device
              auto reader = entry.portableSerialiser->reader(*wrapper, *deviceMetadata);
              ::ngt::AnyBuffer buffer = reader->parameters();
              productMetadata->addTrivialCopy(buffer.data(), buffer.size_bytes());
              toBeSent->pendingRegions.push_back(reader->regions());
            } else if (entry.portableSerialiser or entry.hostSerialiser) {
              // If the product is on host and we have a serialiser for it
              auto reader = entry.portableSerialiser ? entry.portableSerialiser->hostReader(*wrapper)
                                                     : entry.hostSerialiser->reader(*wrapper);
              ::ngt::AnyBuffer buffer = reader->parameters();
              productMetadata->addTrivialCopy(buffer.data(), buffer.size_bytes());
              toBeSent->pendingRegions.push_back(reader->regions());
            } else {
              // If the product is serialised via ROOT
              TClass* cls = entry.wrappedType.getClass();
              if (!cls)
                throw cms::Exception("MPISenderPortable") << "Failed to get TClass for type: " << entry.typeName;
              if (!toBeSent->rootBuffer)
                toBeSent->rootBuffer = std::make_unique<TBufferFile>(TBuffer::kWrite);
              size_t prevLen = toBeSent->rootBuffer->Length();
              cls->Streamer(const_cast<void*>(static_cast<void const*>(wrapper)), *toBeSent->rootBuffer);
              productMetadata->addSerialized(toBeSent->rootBuffer->Length() - prevLen);
            }
          } else {
            productMetadata->addMissing();
          }
        }
      }

      // Send metadata immediately; wait for its completion in runAsync before
      // sending product data. productMetadata will be passed to runAsync so it
      // is kept alive until sendMetadataAsync completes.
      auto productMetadataRequest =
          std::make_shared<MPI_Request>(token.channel()->sendMetadataAsync(instance_, productMetadata));

      // Lambda that waits for device work and the metadata send, then sends
      // all data products, to be passed to runAsync.
      auto sendData =
          [token, instance = instance_, productMetadata, productMetadataRequest, toBeSent, isActive, deviceMetadata]() {
            if (deviceMetadata) {
              alpaka::wait(deviceMetadata->queue());
            }
            MPIChannel::waitMetadata(*productMetadataRequest);
            if (isActive) {
              if (toBeSent->rootBuffer)
                token.channel()->sendBuffer(toBeSent->rootBuffer->Buffer(),
                                            toBeSent->rootBuffer->Length(),
                                            instance,
                                            EDM_MPI_SendSerializedProduct);
              for (auto const& regions : toBeSent->pendingRegions)
                token.channel()->sendTrivialCopyProduct(instance, regions);
            }
          };

      edm::Service<edm::Async> asyncService;
      asyncService->runAsync(
          std::move(holder), std::move(sendData), []() { return "Calling MPISenderPortable::acquire()"; });
    }

    void produce(edm::Event& event, edm::EventSetup const&) final {
      // write a shallow copy of the channel to the output, so other modules can
      // consume it to indicate that they should run after this
      MPIToken token = event.get(upstream_);
      event.emplace(token_, token);

      this->putBackend(event);
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      descriptions.setComment(
          "This module can consume arbitrary host or device event products and copy them "
          "to an \"MPIReceiverPortable\" module in a separate CMSSW job. "
          "Products are serialised using the device serialiser (if available), the host "
          "serialiser (if available), or ROOT as a fallback.");

      edm::ParameterSetDescription product;
      product.add<std::string>("type")->setComment(
          "Type alias of the product. Use \"ALPAKA_ACCELERATOR_NAMESPACE::\" wherever the backend namespace "
          "appears in the type (e.g. \"ALPAKA_ACCELERATOR_NAMESPACE::sistrip::SiStripClusterDevice\") to indicate "
          "that it is a device product; every occurrence of the placeholder is substituted with the backend's "
          "actual namespace at construction time. "
          "For host and ROOT products, use the plain C++ type name with no placeholder.");
      product.add<edm::InputTag>("name")->setComment("Input tag of the product to be sent.");

      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("upstream", {"source"})
          ->setComment(
              "MPI communication channel. Can be an \"MPIController\", \"MPISource\", or "
              "\"MPISenderPortable\"/\"MPIReceiverPortable\". Passing an \"MPIController\" or \"MPISource\" "
              "only identifies the pair of local and remote applications. Passing a sender or receiver "
              "in addition imposes a scheduling dependency.");
      desc.addVPSet("products", product, {})
          ->setComment("Host or device products to be consumed and copied over to a separate CMSSW job.");
      desc.add<int32_t>("instance", 0)
          ->setComment(
              "A value between 1 and 255 used to identify a matching pair of "
              "\"MPISenderPortable\"/\"MPIReceiverPortable\".");
      desc.add<edm::InputTag>("activity", edm::InputTag(""))
          ->setComment(
              "Activity product. If empty (default), sender is always active. "
              "If set but missing in event, the sender skips transfer.");

      descriptions.addWithDefaultLabel(desc);
    }

  private:
    // match the process name as consumes() does
    static bool processMatches(std::string const& process, edm::ProductDescription const& description) {
      if (process.empty()) {
        return true;
      }
      if (process == edm::InputTag::kCurrentProcess) {
        return description.produced();
      }
      return process == description.processName();
    }

    struct Entry {
      edm::InputTag name;
      std::string typeName;  // type name as written in the config
      edm::TypeID typeID;
      edm::EDGetToken token;

      std::unique_ptr<::ngt::SerialiserBase> hostSerialiser;
      std::unique_ptr<ngt::SerialiserBase> portableSerialiser;
      edm::TypeWithDict wrappedType;
      // whether the product is a device product, read and written by the
      // reader() and writer() of portableSerialiser rather than by its
      // hostReader() and hostWriter()
      bool deviceProduct = false;
    };

    edm::EDGetTokenT<MPIToken> const upstream_;
    edm::EDPutTokenT<MPIToken> const token_;
    std::vector<Entry> products_;
    // label and instance of each transform
    std::map<edm::BranchID, edm::InputTag> transforms_;
    edm::InputTag const activity_;
    int32_t const instance_;
    edm::EDGetTokenT<edm::PathStateToken> activityToken_;
    bool hasDeviceProducts_ = false;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MPISenderPortable);
