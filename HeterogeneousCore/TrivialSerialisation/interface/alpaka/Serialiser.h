#ifndef HeterogeneousCore_TrivialSerialisation_interface_alpaka_Serialiser_h
#define HeterogeneousCore_TrivialSerialisation_interface_alpaka_Serialiser_h

#include <any>
#include <memory>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "DataFormats/AlpakaCommon/interface/alpaka/DeviceProductType.h"
#include "DataFormats/AlpakaCommon/interface/alpaka/EDMetadata.h"
#include "DataFormats/Common/interface/Wrapper.h"
#include "DataFormats/Common/interface/WrapperBase.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToHost.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/Reader.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/ReaderBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/Reader.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/SerialiserBase.h"
#include "HeterogeneousCore/TrivialSerialisation/interface/alpaka/Writer.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::ngt {

  template <typename T, typename TQueue>
  concept HasCopyToHost = requires(TQueue& q, T const& t) {
    { cms::alpakatools::CopyToHost<T>::copyAsync(q, t) };
  };

  template <typename T, typename TQueue>
  concept HasCopyToDevice = requires(TQueue& q, T const& t) {
    { cms::alpakatools::CopyToDevice<T>::copyAsync(q, t) };
  };

  // Get through CopyToHost<T> the host-equivalent of T
  template <typename T, typename TQueue>
    requires HasCopyToHost<T, TQueue>
  using HostTypeOf = std::remove_cvref_t<decltype(cms::alpakatools::CopyToHost<T>::copyAsync(
      std::declval<TQueue&>(), std::declval<T const&>()))>;

  // Check that CopyToHost<T> exists and returns THost
  template <typename T, typename THost, typename TQueue>
  concept CopyToHostReturns = HasCopyToHost<T, TQueue> and std::is_same_v<HostTypeOf<T, TQueue>, THost>;

  // Concrete Serialiser for device products.
  // T is the inner product type (e.g. PortableDeviceCollection<...>), and
  // THost is the corresponding host type (e.g. PortableHostCollection<...>).
  template <typename T, typename THost>
  class Serialiser : public SerialiserBase {
    // on the CPU backends T and THost are the same type, so there is no H to D
    // transformation
    static constexpr bool hasCopyToDevice_ =
        not std::is_same_v<Device, alpaka::DevCpu> and HasCopyToDevice<THost, Queue>;

    // check that THost is the host-equivalent of T, that is the type returned
    // by CopyToHost<T> if it exists, or T itself on the CPU backends
    static_assert(not HasCopyToHost<T, Queue> or CopyToHostReturns<T, THost, Queue>,
                  "CopyToHost<T>::copyAsync() must return a host product of type THost!");
    static_assert(not std::is_same_v<Device, alpaka::DevCpu> or std::is_same_v<T, THost>,
                  "On the CPU backends, T and THost must be the same type!");

  public:
    using WrapperType = edm::Wrapper<detail::DeviceProductType<T>>;

    std::unique_ptr<WriterBase> writer() override { return std::make_unique<Writer<T>>(); }

    std::unique_ptr<const ReaderBase> reader(edm::WrapperBase const& wrapper, EDMetadata& metadata) override {
      WrapperType const& w = dynamic_cast<WrapperType const&>(wrapper);
      if constexpr (detail::useProductDirectly) {
        return std::make_unique<Reader<T>>(w.bareProduct());
      } else {
        return std::make_unique<Reader<T>>(w.bareProduct().template getSynchronized<EDMetadata>(metadata));
      }
    }

    // The methods below are not really related to serialisation. They might be
    // moved elsewhere when a better place for them is found.
    std::type_info const& productTypeID() const override { return typeid(detail::DeviceProductType<T>); }

    std::type_info const& hostProductTypeID() const override { return typeid(THost); }

    std::unique_ptr<const ::ngt::ReaderBase> hostReader(edm::WrapperBase const& wrapper) const override {
      return std::make_unique<::ngt::Reader<THost>>(dynamic_cast<edm::Wrapper<THost> const&>(wrapper));
    }

    std::unique_ptr<WriterBase> hostWriter() const override { return std::make_unique<HostWriter<THost>>(); }

    bool hasCopyToHost() const override { return HasCopyToHost<T, Queue>; }

    bool hasCopyToDevice() const override { return hasCopyToDevice_; }

    std::function<std::shared_ptr<Queue>(edm::WrapperBase const&)> getQueue() const override {
      if constexpr (not detail::useProductDirectly) {
        return [](edm::WrapperBase const& wb) -> std::shared_ptr<Queue> {
          auto const& deviceProduct = dynamic_cast<WrapperType const&>(wb).bareProduct();
          return deviceProduct.template metadata<EDMetadata>().shared_queue();
        };
      }
      return nullptr;
    }

    std::function<std::any(Queue&, EDMetadata&, edm::WrapperBase const&)> preTransformDtoH() const override {
      if constexpr (HasCopyToHost<T, Queue>) {
        using CopyT = cms::alpakatools::CopyToHost<T>;

        return [](Queue& queue, EDMetadata& metadata, edm::WrapperBase const& wb) -> std::any {
          auto const& deviceProduct = dynamic_cast<WrapperType const&>(wb).bareProduct();
          T const& productOnDevice = deviceProduct.template getSynchronized<EDMetadata>(metadata);
          auto productOnHost = CopyT::copyAsync(queue, productOnDevice);
          return std::make_shared<THost>(std::move(productOnHost));
        };
      } else {
        return nullptr;
      }
    }

    std::function<std::unique_ptr<edm::WrapperBase>(std::any const&)> transformDtoH() const override {
      if constexpr (HasCopyToHost<T, Queue>) {
        using CopyT = cms::alpakatools::CopyToHost<T>;

        return [](std::any const& cache) -> std::unique_ptr<edm::WrapperBase> {
          auto& productOnHost = *std::any_cast<std::shared_ptr<THost>>(cache);
          if constexpr (requires { CopyT::postCopy(productOnHost); }) {
            CopyT::postCopy(productOnHost);
          }
          return std::make_unique<edm::Wrapper<THost>>(edm::WrapperBase::Emplace{}, std::move(productOnHost));
        };
      } else {
        return nullptr;
      }
    }

    std::function<std::any(Queue&, edm::WrapperBase const&)> preTransformHtoD() const override {
      if constexpr (hasCopyToDevice_) {
        using CopyT = cms::alpakatools::CopyToDevice<THost>;
        using DeviceProductType =
            std::remove_cvref_t<decltype(CopyT::copyAsync(std::declval<Queue&>(), std::declval<THost const&>()))>;
        static_assert(std::is_same_v<DeviceProductType, T>,
                      "CopyToDevice<THost>::copyAsync() must return a device product of type T!");

        return [](Queue& queue, edm::WrapperBase const& wb) -> std::any {
          auto const& hostProduct = dynamic_cast<edm::Wrapper<THost> const&>(wb).bareProduct();
          auto productOnDevice = CopyT::copyAsync(queue, hostProduct);
          return std::make_shared<DeviceProductType>(std::move(productOnDevice));
        };
      } else {
        return nullptr;
      }
    }

    std::function<std::unique_ptr<edm::WrapperBase>(std::any const&, std::shared_ptr<EDMetadata>)> transformHtoD()
        const override {
      if constexpr (hasCopyToDevice_) {
        return [](std::any const& cache, std::shared_ptr<EDMetadata> metadata) -> std::unique_ptr<edm::WrapperBase> {
          auto& productOnDevice = *std::any_cast<std::shared_ptr<T>>(cache);
          if constexpr (detail::useProductDirectly) {
            return std::make_unique<WrapperType>(edm::WrapperBase::Emplace{}, std::move(productOnDevice));
          } else {
            return std::make_unique<WrapperType>(
                edm::WrapperBase::Emplace{}, std::move(metadata), std::move(productOnDevice));
          }
        };
      } else {
        return nullptr;
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ngt

#endif  // HeterogeneousCore_TrivialSerialisation_interface_alpaka_Serialiser_h
