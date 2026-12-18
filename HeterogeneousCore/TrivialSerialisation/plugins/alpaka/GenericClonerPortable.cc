/*
 * This Alpaka EDProducer clones host or device event products declared in
 * its configuration, using the plugin-based NGT trivial serialisation.
 *
 * - Host type aliases (e.g. "portabletest::TestHostCollection") are cloned
 *   with std::memcpy. If a matching portable serialiser is registered, it reads
 *   the product and allocates the clone through the work queue, and the H->D
 *   transformation is also registered at construction time. Otherwise the host
 *   TrivialSerialisation mechanism is used.
 *
 * - Device type aliases (e.g. "sistrip::SiStripClusterDevice") are cloned on
 *   device using alpaka::memcpy. The D->H transformation is registered if
 *   available.
 *
 * Products are configured as a VPSet with type and InputTag.
 */

// C++ include files
#include <cassert>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <TBufferFile.h>
#include <TClass.h>
#include <TDictAttributeMap.h>

// CMSSW include files
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/WrapperBaseHandle.h"
#include "FWCore/Framework/interface/WrapperBaseOrphanHandle.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Reflection/interface/TypeWithDict.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TypeID.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDMetadataSentry.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ProducerBase.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/ReaderBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/SerialiserFactory.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/WriterBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/ReaderBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserFactoryDevice.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/WriterBase.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::ngt {

  namespace {
    // Copy the memory regions of a host product into the ones of its clone
    void copyHostRegions(std::vector<std::span<const std::byte>> const& sources,
                         std::vector<std::span<std::byte>> const& targets) {
      assert(sources.size() == targets.size());
      for (size_t j = 0; j < sources.size(); ++j) {
        assert(sources[j].data() != nullptr);
        assert(targets[j].data() != nullptr);
        assert(targets[j].size_bytes() == sources[j].size_bytes());
        std::memcpy(targets[j].data(), sources[j].data(), sources[j].size_bytes());
      }
    }
  }  // namespace

  class GenericClonerPortable : public ProducerBase<edm::stream::EDProducer> {
  public:
    explicit GenericClonerPortable(edm::ParameterSet const& config);
    ~GenericClonerPortable() override = default;

    void produce(edm::Event& event, edm::EventSetup const&) final;

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  private:
    struct Entry {
      std::string typeName;  // human-readable type name from config
      edm::TypeID typeID;
      edm::EDGetToken getToken;
      edm::EDPutToken putToken;
      std::unique_ptr<ngt::SerialiserBase> portableSerialiser;
      std::unique_ptr<::ngt::SerialiserBase> hostSerialiser;
      edm::TypeWithDict wrappedType;
      // whether the product is a device product, read and written by the
      // reader() and writer() of portableSerialiser rather than by its
      // hostReader() and hostWriter()
      bool deviceProduct = false;
    };

    std::vector<Entry> eventProducts_;
    bool hasDeviceProducts_ = false;
    // whether each event needs an EDMetadata, because some products are
    // allocated through its work queue
    bool needsMetadata_ = false;
    bool verbose_;
  };

  GenericClonerPortable::GenericClonerPortable(edm::ParameterSet const& config)
      : ProducerBase<edm::stream::EDProducer>(config), verbose_(config.getUntrackedParameter<bool>("verbose")) {
    auto const& products = config.getParameter<std::vector<edm::ParameterSet>>("products");
    eventProducts_.reserve(products.size());

    for (auto const& product : products) {
      auto const& type = product.getParameter<std::string>("type");
      auto const& src = product.getParameter<edm::InputTag>("src");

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
        edm::TypeWithDict const deviceTypeTwd = edm::TypeWithDict::byName(deviceTypeName);
        if (bool(deviceTypeTwd)) {
          portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(deviceTypeTwd.typeInfo().name());
        }
        if (!portableSerialiser) {
          // No ROOT dictionary for this alpaka type alias (e.g. on the
          // CPU/serial backend, where it is just a `using` alias for the
          // host type). Fall back to the namespaced-string key registered by
          // DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN.
          portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(deviceTypeName);
        }
      }

      if (portableSerialiser) {
        entry.typeID = edm::TypeID{portableSerialiser->productTypeID()};
        entry.getToken = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, src);
        hasDeviceProducts_ = true;
        needsMetadata_ = true;

        if (portableSerialiser->hasCopyToHost()) {
          entry.putToken = this->produces(src.instance())
                               .deviceProduces(edm::TypeID{portableSerialiser->productTypeID()},
                                               edm::TypeID{portableSerialiser->hostProductTypeID()},
                                               portableSerialiser->getQueue(),
                                               portableSerialiser->preTransformDtoH(),
                                               portableSerialiser->transformDtoH());
        } else {
          entry.putToken =
              this->producesCollector().template produces<edm::TransitionAction::Event>(entry.typeID, src.instance());
        }

        entry.portableSerialiser = std::move(portableSerialiser);
        entry.deviceProduct = true;

        if (verbose_) {
          edm::LogInfo("GenericClonerPortable") << "will clone device product of type '" << type << "', " << src;
        }

        eventProducts_.emplace_back(std::move(entry));
        continue;
      }

      // Check 2: "type" could be a host type alias "T" for which a portable
      // serialiser exists, which provides a reader and a writer for the host
      // type and the H->D transform, or else a host serialiser registered in
      // the host SerialiserFactory.
      edm::TypeWithDict twd = edm::TypeWithDict::byName(bareType);
      std::unique_ptr<::ngt::SerialiserBase> hostSerialiser;
      if (bool(twd)) {
        portableSerialiser = ngt::SerialiserFactoryDevice::get()->tryToCreate(twd.typeInfo().name());
        if (not portableSerialiser) {
          hostSerialiser = ::ngt::SerialiserFactory::get()->tryToCreate(twd.typeInfo().name());
        }
      }

      if ((portableSerialiser or hostSerialiser) and bool(twd)) {
        entry.typeID = edm::TypeID{twd.typeInfo()};
        entry.getToken = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, src);

        if (portableSerialiser && portableSerialiser->hasCopyToDevice()) {
          entry.putToken = this->produces(src.instance())
                               .produces(edm::TypeID{portableSerialiser->hostProductTypeID()},
                                         edm::TypeID{portableSerialiser->productTypeID()},
                                         portableSerialiser->preTransformHtoD(),
                                         portableSerialiser->transformHtoD());
        } else {
          entry.putToken =
              this->producesCollector().template produces<edm::TransitionAction::Event>(entry.typeID, src.instance());
        }

        if (portableSerialiser) {
          // Allocate the clone through the alpaka queue. This makes memory
          // allocations more efficient.
          entry.portableSerialiser = std::move(portableSerialiser);
          needsMetadata_ = true;
        } else {
          entry.hostSerialiser = std::move(hostSerialiser);
        }

        if (verbose_) {
          edm::LogInfo("GenericClonerPortable") << "will clone host product of type '" << type << "', label '"
                                                << src.label() << "', instance '" << src.instance() << "'";
        }

        eventProducts_.emplace_back(std::move(entry));
        continue;
      }

      // Check 3: Fall back to ROOT serialisation, if a ROOT dictionary is
      // found for this type.
      edm::TypeWithDict wrappedTwd = edm::TypeWithDict::byName("edm::Wrapper<" + bareType + ">");
      if (!twd || !wrappedTwd.getClass()) {
        throw cms::Exception("GenericClonerPortable")
            << "No serialisation mechanism (device or host TrivialSerialisation, or ROOT dictionaries) found for "
               "type '"
            << type
            << "'. Please register a serialiser via DEFINE_TRIVIAL_SERIALISER_PLUGIN or "
               "DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN, or ensure a ROOT dictionary exists for this type.";
      }
      // Check if the type is transient. If it is, it cannot be serialised
      // with ROOT.
      TDictAttributeMap* attributes = wrappedTwd.getClass()->GetAttributeMap();
      if (attributes and attributes->HasKey("persistent") and
          std::strcmp(attributes->GetPropertyAsString("persistent"), "false") == 0) {
        // persistent = false -> transient = true
        throw cms::Exception("GenericClonerPortable")
            << "Type '" << type
            << "' is transient (persistent = \"false\"), so it cannot be serialised with ROOT. "
               "Please register a serialiser via DEFINE_TRIVIAL_SERIALISER_PLUGIN or "
               "DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN.";
      }

      entry.typeID = edm::TypeID{twd.typeInfo()};
      entry.getToken = this->consumes(edm::TypeToGet{entry.typeID, edm::PRODUCT_TYPE}, src);
      entry.putToken =
          this->producesCollector().template produces<edm::TransitionAction::Event>(entry.typeID, src.instance());
      entry.wrappedType = wrappedTwd;

      if (verbose_) {
        edm::LogInfo("GenericClonerPortable") << "will clone ROOT-serialised product of type '" << type << "', label '"
                                              << src.label() << "', instance '" << src.instance() << "'";
      }

      eventProducts_.emplace_back(std::move(entry));
      continue;
    }
  }

  void GenericClonerPortable::produce(edm::Event& event, edm::EventSetup const& /*unused*/) {
    std::unique_ptr<::ALPAKA_ACCELERATOR_NAMESPACE::detail::EDMetadataSentry> sentry;
    if (needsMetadata_) {
      sentry = std::make_unique<::ALPAKA_ACCELERATOR_NAMESPACE::detail::EDMetadataSentry>(event.streamID(),
                                                                                          this->synchronize());
    }

    for (auto& entry : eventProducts_) {
      edm::Handle<edm::WrapperBase> handle(entry.typeID.typeInfo());
      event.getByToken(entry.getToken, handle);
      edm::WrapperBase const* wrapper = handle.product();
      if (wrapper == nullptr) {
        throw edm::Exception(edm::errors::ProductNotFound)
            << "Product of type '" << entry.typeName << "' not found in event.";
      }

      if (entry.portableSerialiser and not entry.deviceProduct) {
        auto reader = entry.portableSerialiser->hostReader(*wrapper);
        auto writer = entry.portableSerialiser->hostWriter();

        writer->initialize(sentry->metadata()->queue(), reader->parameters());
        copyHostRegions(reader->regions(), writer->regions());
        writer->finalize();
        event.put(entry.putToken, writer->get(sentry->metadata()));
      } else if (entry.hostSerialiser) {
        auto reader = entry.hostSerialiser->reader(*wrapper);
        auto writer = entry.hostSerialiser->writer();

        writer->initialize(reader->parameters());
        copyHostRegions(reader->regions(), writer->regions());
        writer->finalize();
        event.put(entry.putToken, writer->get());
      } else if (entry.deviceProduct) {
        auto reader = entry.portableSerialiser->reader(*wrapper, *sentry->metadata());
        auto writer = entry.portableSerialiser->writer();

        writer->initialize(sentry->metadata()->queue(), reader->parameters());

        auto targets = writer->regions();
        auto sources = reader->regions();

        assert(sources.size() == targets.size());
        for (size_t j = 0; j < sources.size(); ++j) {
          assert(sources[j].data() != nullptr);
          assert(targets[j].data() != nullptr);
          assert(targets[j].size_bytes() == sources[j].size_bytes());
          alpaka::memcpy(sentry->metadata()->queue(),
                         cms::alpakatools::make_device_view(sentry->metadata()->queue(), targets[j]),
                         cms::alpakatools::make_device_view(sentry->metadata()->queue(), sources[j]));
        }

        writer->finalize();
        event.put(entry.putToken, writer->get(sentry->metadata()));
      } else {
        TClass* cls = entry.wrappedType.getClass();
        if (!cls) {
          throw edm::Exception(edm::errors::LogicError)
              << "Failed to get ROOT dictionary class for type '" << entry.typeName << "'.";
        }

        TBufferFile serializedBuffer(TBuffer::kWrite);
        serializedBuffer.WriteObjectAny(wrapper, cls, false);

        serializedBuffer.SetReadMode();
        serializedBuffer.Reset();

        auto clone =
            std::unique_ptr<edm::WrapperBase>(reinterpret_cast<edm::WrapperBase*>(serializedBuffer.ReadObjectAny(cls)));
        if (!clone) {
          throw edm::Exception(edm::errors::LogicError)
              << "Failed to deserialize ROOT product for type '" << entry.typeName << "'.";
        }
        event.put(entry.putToken, std::move(clone));
      }
    }

    this->putBackend(event);
    if (sentry) {
      // only the device products launch work on the work queue
      sentry->finish(hasDeviceProducts_);
    }
  }

  void GenericClonerPortable::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    descriptions.setComment(
        "This Alpaka EDProducer will clone all the host or device event products declared by its configuration, "
        "using the Host or Device TrivialSerialisation mechanism. ");

    edm::ParameterSetDescription product;
    product.add<std::string>("type")->setComment(
        "Type alias of the product to clone. Use the host type alias "
        "(e.g. \"portabletest::TestHostCollection\") to clone a host product, or use the literal "
        "\"ALPAKA_ACCELERATOR_NAMESPACE::\" wherever the backend namespace appears in the device type alias "
        "(e.g. \"ALPAKA_ACCELERATOR_NAMESPACE::sistrip::SiStripClusterDevice\") to clone a device product; "
        "every occurrence of the placeholder is substituted with this backend's actual namespace at "
        "construction time.");
    product.add<edm::InputTag>("src")->setComment("InputTag (label and instance) of the product to clone.");

    edm::ParameterSetDescription desc;
    desc.addVPSet("products", product, {})->setComment("Host or device products to be cloned.");
    desc.addUntracked<bool>("verbose", false)->setComment("Print the type names of the products that will be cloned.");

    descriptions.addWithDefaultLabel(desc);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ngt

DEFINE_FWK_ALPAKA_MODULE(ngt::GenericClonerPortable);
