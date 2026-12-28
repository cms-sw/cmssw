#ifndef DataFormats_SoATemplate_interface_SoABlocks_h
#define DataFormats_SoATemplate_interface_SoABlocks_h

/*
 * SoA Blocks: collection of SoA layouts (blocks) that can be accessed in a structured way.
 */

#include <array>
#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <type_traits>

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

#define _DECLARE_SOA_BLOCKS_STREAM_INFO_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                       \
  _soa_impl_os << EDM_CONCATENATE(NAME, _);                                                       \
  _soa_impl_offset += LayoutFor<LAYOUT_NAME>::computeDataSize(                                    \
      cms::soa::detail::extractSegment<LayoutFor<LAYOUT_NAME>, blocksNumberFlat>(sizes_, index)); \
  index += cms::soa::detail::nBlocks<LayoutFor<LAYOUT_NAME>>();

#define _DECLARE_SOA_BLOCKS_STREAM_INFO(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_SOA_BLOCKS_STREAM_INFO_IMPL)

/*
 * Declare accessors for the View of each block
 */
#define _DECLARE_ACCESSORS_VIEW_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                   \
  SOA_HOST_DEVICE SOA_INLINE constexpr ViewFor<LayoutFor<LAYOUT_NAME>> NAME() {              \
    return LayoutFor<LAYOUT_NAME>::const_cast_View(base_type::EDM_CONCATENATE(NAME, View_)); \
  }

#define _DECLARE_ACCESSORS_VIEW_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_ACCESSORS_VIEW_BLOCKS_IMPL)

/*
 * Declare parameters for contructing the View of an SoA by blocks
 * using different views for each block
 */
#define _DECLARE_VIEW_CONSTRUCTOR_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (ViewFor<LayoutFor<LAYOUT_NAME>> NAME)
#define _DECLARE_VIEW_CONSTRUCTOR_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_VIEW_CONSTRUCTOR_BLOCKS_IMPL)

/*
 * Build the View of each block
 */
#define _INITIALIZE_MEMBER_VIEW_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (NAME)
#define _INITIALIZE_MEMBER_VIEW_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _INITIALIZE_MEMBER_VIEW_BLOCKS_IMPL)

/**
 * Pointers to blocks for referencing by name
 */
#define _DECLARE_BLOCKS_POINTERS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                           \
  SOA_HOST_DEVICE SOA_INLINE constexpr auto const* EDM_CONCATENATE(addressOf_, NAME)() const { \
    return parent_.EDM_CONCATENATE(NAME, _).metadata().data();                                 \
  }                                                                                            \
  SOA_HOST_DEVICE SOA_INLINE constexpr auto* EDM_CONCATENATE(addressOf_, NAME)() {             \
    return parent_.EDM_CONCATENATE(NAME, _).metadata().data();                                 \
  }

#define _DECLARE_BLOCKS_POINTERS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_BLOCKS_POINTERS_IMPL)

/*
 * Declare accessors for the ConstView of each block
 */
#define _DECLARE_ACCESSORS_CONST_VIEW_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                 \
  SOA_HOST_DEVICE SOA_INLINE constexpr const ConstViewFor<LayoutFor<LAYOUT_NAME>> NAME() const { \
    return EDM_CONCATENATE(NAME, View_);                                                         \
  }

#define _DECLARE_ACCESSORS_CONST_VIEW_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_ACCESSORS_CONST_VIEW_BLOCKS_IMPL)

/*
 * Build the ConstView of each block from the corresponding Layout
 */
#define _DECLARE_MEMBER_CONST_VIEW_CONSTRUCTION_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (EDM_CONCATENATE(NAME, View_)(blocks.EDM_CONCATENATE(NAME, _)))

#define _DECLARE_MEMBER_CONST_VIEW_CONSTRUCTION_BLOCKS(SPEC) \
  _EXEC_IF_BLOCK(SPEC, _DECLARE_MEMBER_CONST_VIEW_CONSTRUCTION_BLOCKS_IMPL)

/*
 * Declare parameters for contructing the ConstView of an SoA by blocks
 * using different const views for each block
 */
#define _DECLARE_CONST_VIEW_CONSTRUCTOR_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (ConstViewFor<LayoutFor<LAYOUT_NAME>> NAME)

#define _DECLARE_CONST_VIEW_CONSTRUCTOR_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_CONST_VIEW_CONSTRUCTOR_BLOCKS_IMPL)

/*
 * Build the ConstView of each block
 */
#define _INITIALIZE_MEMBER_CONST_VIEW_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (EDM_CONCATENATE(NAME, View_){NAME})

#define _INITIALIZE_MEMBER_CONST_VIEW_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _INITIALIZE_MEMBER_CONST_VIEW_BLOCKS_IMPL)

/*
 * Initialize the array of sizes for the View of an SoA by blocks
 */
#define _DECLARE_CONST_VIEW_SIZES_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)          \
  if constexpr (requires { LayoutFor<LAYOUT_NAME>::blocksNumberFlat; }) {      \
    const auto sizes = EDM_CONCATENATE(NAME, View_).metadata().size();         \
    for (size_type i = 0; i < LayoutFor<LAYOUT_NAME>::blocksNumberFlat; ++i) { \
      sizes_[idx++] = sizes[i];                                                \
    }                                                                          \
  } else {                                                                     \
    sizes_[idx++] = EDM_CONCATENATE(NAME, View_).metadata().size();            \
  }

#define _DECLARE_CONST_VIEW_SIZES(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_CONST_VIEW_SIZES_IMPL)

/*
 * Declare the data members for the ConstView of the SoA by blocks
 */
#define _DECLARE_MEMBERS_CONST_VIEW_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  ConstViewFor<LayoutFor<LAYOUT_NAME>> EDM_CONCATENATE(NAME, View_);

#define _DECLARE_MEMBERS_CONST_VIEW_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_MEMBERS_CONST_VIEW_BLOCKS_IMPL)

/**
 * Declare the const_cast version of the blocks
 * This is used to convert a ConstView into a View
 */
#define _DECLARE_CONST_CAST_VIEWS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (LayoutFor<LAYOUT_NAME>::const_cast_View(view.NAME()))

#define _DECLARE_CONST_CAST_VIEWS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_CONST_CAST_VIEWS_IMPL)

/*
 * Declare accessors for the Layout of each block
 */
#define _DECLARE_LAYOUTS_ACCESSORS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  constexpr LayoutFor<LAYOUT_NAME> NAME() { return EDM_CONCATENATE(NAME, _); }

#define _DECLARE_LAYOUTS_ACCESSORS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_LAYOUTS_ACCESSORS_IMPL)

/*
 * Computation of the size for each block
 */
#define _ACCUMULATE_SOA_BLOCKS_SIZE_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                          \
  _soa_impl_ret += LayoutFor<LAYOUT_NAME>::computeDataSize(                                      \
      cms::soa::detail::extractSegment<LayoutFor<LAYOUT_NAME>, blocksNumberFlat>(sizes, index)); \
  index += cms::soa::detail::nBlocks<LayoutFor<LAYOUT_NAME>>();

#define _ACCUMULATE_SOA_BLOCKS_SIZE(SPEC) _EXEC_IF_BLOCK(SPEC, _ACCUMULATE_SOA_BLOCKS_SIZE_IMPL)

/*
 * Assignment of spans to each block
 */
#define _ASSIGN_SPANS_TO_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (typename LayoutFor<LAYOUT_NAME>::Descriptor(view.NAME()))

#define _ASSIGN_SPANS_TO_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _ASSIGN_SPANS_TO_BLOCKS_IMPL)

/*
 * Assignment of const spans to each block
 */
#define _ASSIGN_CONST_SPANS_TO_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (typename LayoutFor<LAYOUT_NAME>::ConstDescriptor(view.NAME()))

#define _ASSIGN_CONST_SPANS_TO_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _ASSIGN_CONST_SPANS_TO_BLOCKS_IMPL)

/*
 * Declaration of the descriptor by composition of descriptors of each block
 */
#define _DECLARE_DESCRIPTOR_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (typename LayoutFor<LAYOUT_NAME>::Descriptor)
#define _DECLARE_DESCRIPTOR_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_DESCRIPTOR_BLOCKS_IMPL)

/*
 * Declaration of the const descriptor by composition of descriptors of each block
 */
#define _DECLARE_CONST_DESCRIPTOR_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (typename LayoutFor<LAYOUT_NAME>::ConstDescriptor)

#define _DECLARE_CONST_DESCRIPTOR_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_CONST_DESCRIPTOR_BLOCKS_IMPL)

/*
 * Names of the blocks, in the same order as the descriptors of each block
 */
#define _DECLARE_BLOCK_NAME_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (EDM_STRINGIZE(NAME))
#define _DECLARE_BLOCK_NAME(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_BLOCK_NAME_IMPL)

/*
 * Computation of the block location in the memory layout (at SoA by blocks construction time)
 */
#define _DECLARE_MEMBER_CONSTRUCTION_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                                 \
  EDM_CONCATENATE(NAME, _) = LayoutFor<LAYOUT_NAME>(                                                            \
      mem + offset, cms::soa::detail::extractSegment<LayoutFor<LAYOUT_NAME>, blocksNumberFlat>(sizes_, index)); \
  offset += LayoutFor<LAYOUT_NAME>::computeDataSize(                                                            \
      cms::soa::detail::extractSegment<LayoutFor<LAYOUT_NAME>, blocksNumberFlat>(sizes_, index));               \
  index += cms::soa::detail::nBlocks<LayoutFor<LAYOUT_NAME>>();

#define _DECLARE_MEMBER_CONSTRUCTION_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_MEMBER_CONSTRUCTION_BLOCKS_IMPL)

/*
 * Call default constructor for each block
 */
#define _DECLARE_MEMBER_TRIVIAL_CONSTRUCTION_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) (EDM_CONCATENATE(NAME, _)())

#define _DECLARE_MEMBER_TRIVIAL_CONSTRUCTION_BLOCKS(SPEC) \
  _EXEC_IF_BLOCK(SPEC, _DECLARE_MEMBER_TRIVIAL_CONSTRUCTION_BLOCKS_IMPL)

/*
 * Computate number of blocks
 */
#define _COUNT_SOA_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME)                   \
  soa_blocks_count_flat += cms::soa::detail::nBlocks<LayoutFor<LAYOUT_NAME>>(); \
  soa_blocks_count += 1;

#define _COUNT_SOA_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _COUNT_SOA_BLOCKS_IMPL)

/*
 * Call the copy constructor for each block
 */
#define _DECLARE_BLOCK_MEMBER_COPY_CONSTRUCTION_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  (EDM_CONCATENATE(NAME, _)(_soa_impl_other.EDM_CONCATENATE(NAME, _)))

#define _DECLARE_BLOCK_MEMBER_COPY_CONSTRUCTION(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_BLOCK_MEMBER_COPY_CONSTRUCTION_IMPL)

/*
 * Call the assignment operator for each block
 */
#define _DECLARE_BLOCKS_MEMBER_ASSIGNMENT_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  EDM_CONCATENATE(NAME, _) = _soa_impl_other.EDM_CONCATENATE(NAME, _);

#define _DECLARE_BLOCKS_MEMBER_ASSIGNMENT(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_BLOCKS_MEMBER_ASSIGNMENT_IMPL)

/*
 * Call the deepCopy method for each block
 */
#define _DEEP_COPY_VIEW_COLUMNS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) EDM_CONCATENATE(NAME, _).deepCopy(view.NAME());
#define _DEEP_COPY_VIEW_COLUMNS(SPEC) _EXEC_IF_BLOCK(SPEC, _DEEP_COPY_VIEW_COLUMNS_IMPL)

/*
 * Call the deepCopyTruncated method for each block
 */
#define _DEEP_COPY_TRUNCATED_VIEW_COLUMNS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  EDM_CONCATENATE(NAME, _).deepCopyTruncated(view.NAME());

#define _DEEP_COPY_TRUNCATED_VIEW_COLUMNS(SPEC) _EXEC_IF_BLOCK(SPEC, _DEEP_COPY_TRUNCATED_VIEW_COLUMNS_IMPL)

/*
 * Call ROOTReadstreamer for each block.
 */
#define _STREAMER_READ_SOA_BLOCK_DATA_MEMBER_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  EDM_CONCATENATE(NAME, _).ROOTReadStreamer(onfile.EDM_CONCATENATE(NAME, _));

#define _STREAMER_READ_SOA_BLOCK_DATA_MEMBER(SPEC) _EXEC_IF_BLOCK(SPEC, _STREAMER_READ_SOA_BLOCK_DATA_MEMBER_IMPL)

/*
 * Call ROOTStreamerCleaner for each block.
 */
#define _ROOT_FREE_SOA_BLOCK_COLUMN_OR_SCALAR_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) \
  EDM_CONCATENATE(NAME, _).ROOTStreamerCleaner();

#define _ROOT_FREE_SOA_BLOCK_COLUMN_OR_SCALAR(SPEC) _EXEC_IF_BLOCK(SPEC, _ROOT_FREE_SOA_BLOCK_COLUMN_OR_SCALAR_IMPL)

/*
 * Declare the data members for the SoA by blocks
 */
#define _DECLARE_MEMBERS_BLOCKS_IMPL(VALUE_TYPE, NAME, LAYOUT_NAME) LayoutFor<LAYOUT_NAME> EDM_CONCATENATE(NAME, _);
#define _DECLARE_MEMBERS_BLOCKS(SPEC) _EXEC_IF_BLOCK(SPEC, _DECLARE_MEMBERS_BLOCKS_IMPL)

/*
 * A macro defining a SoA by blocks layout (collection of SoA layouts)
 */
// clang-format off
#define GENERATE_SOA_BLOCKS(CLASS, ...)                                                                                \
  template <CMS_SOA_BYTE_SIZE_TYPE ALIGNMENT = cms::soa::CacheLineSize::defaultSize,                                   \
            bool ALIGNMENT_ENFORCEMENT = cms::soa::AlignmentEnforcement::relaxed>                                      \
  struct CLASS {                                                                                                       \
    template <template <CMS_SOA_BYTE_SIZE_TYPE, bool> class LAYOUT>                                                    \
    using LayoutFor = LAYOUT<ALIGNMENT, ALIGNMENT_ENFORCEMENT>;                                                        \
    using size_type = cms::soa::size_type;                                                                             \
    using byte_size_type = cms::soa::byte_size_type;                                                                   \
    constexpr static byte_size_type alignment = ALIGNMENT;                                                             \
    constexpr static bool alignmentEnforcement = ALIGNMENT_ENFORCEMENT;                                                \
                                                                                                                       \
    template <CMS_SOA_BYTE_SIZE_TYPE VIEW_ALIGNMENT = cms::soa::CacheLineSize::defaultSize,                            \
            bool VIEW_ALIGNMENT_ENFORCEMENT = cms::soa::AlignmentEnforcement::relaxed,                                 \
            bool RESTRICT_QUALIFY = cms::soa::RestrictQualify::Default,                                                \
            cms::soa::RangeChecking::Mode RANGE_CHECKING = cms::soa::RangeChecking::Default>                           \
    struct ViewTemplateFreeParams;                                                                                     \
                                                                                                                       \
    SOA_HOST_ONLY                                                                                                      \
    void soaToStreamInternal(std::ostream & _soa_impl_os) const {                                                      \
      _soa_impl_os << #CLASS "([";                                                                                     \
      for (auto it = sizes_.begin(); it != sizes_.end(); ++it) {                                                       \
          if (it != sizes_.begin()) {_soa_impl_os << ", ";}                                                            \
          _soa_impl_os << *it;                                                                                         \
      }                                                                                                                \
      _soa_impl_os << "] elements, in " << blocksNumber << " blocks, byte alignement= " << alignment << "): \n";       \
      _soa_impl_os << "  sizeof(" #CLASS "): " << sizeof(CLASS) << "\n";                                               \
      _soa_impl_os << "  The " << blocksNumber << " blocks are:\n\n";                                                  \
      byte_size_type _soa_impl_offset = 0;                                                                             \
      size_type index = 0;                                                                                             \
      _ITERATE_ON_ALL(_DECLARE_SOA_BLOCKS_STREAM_INFO, __VA_ARGS__)                                                    \
      _soa_impl_os << "Final offset of all blocks = " << _soa_impl_offset << " computeDataSize(...): "                 \
      << computeDataSize(sizes_) << "\n\n";                                                                            \
    }                                                                                                                  \
                                                                                                                       \
    /* Helper function to compute the total number of blocks */                                                        \
    static constexpr std::pair<size_type, size_type> computeBlocksNumber() {                                           \
      size_type soa_blocks_count_flat = 0;                                                                             \
      size_type soa_blocks_count = 0;                                                                                  \
      _ITERATE_ON_ALL(_COUNT_SOA_BLOCKS, __VA_ARGS__)                                                                  \
      return {soa_blocks_count_flat, soa_blocks_count};                                                                \
    }                                                                                                                  \
                                                                                                                       \
    static constexpr size_type blocksNumberFlat = computeBlocksNumber().first;                                         \
    static constexpr size_type blocksNumber = computeBlocksNumber().second;                                            \
                                                                                                                       \
    /* Helper function used by caller to externally allocate the storage */                                            \
    static constexpr byte_size_type computeDataSize(std::array<size_type, blocksNumberFlat> sizes) {                   \
      byte_size_type _soa_impl_ret = 0;                                                                                \
      size_type index = 0;                                                                                             \
      _ITERATE_ON_ALL(_ACCUMULATE_SOA_BLOCKS_SIZE, __VA_ARGS__)                                                        \
      return _soa_impl_ret;                                                                                            \
    }                                                                                                                  \
                                                                                                                       \
    /**                                                                                                                \
     * Helper/friend class allowing SoA by blocks introspection.                                                       \
     */                                                                                                                \
    struct Metadata {                                                                                                  \
      friend CLASS;                                                                                                    \
      SOA_HOST_DEVICE SOA_INLINE constexpr std::array<size_type, blocksNumberFlat> size() const {                      \
        return parent_.sizes_;                                                                                         \
      }                                                                                                                \
      SOA_HOST_DEVICE SOA_INLINE constexpr byte_size_type byteSize() const {                                           \
        return CLASS::computeDataSize(parent_.sizes_);                                                                 \
      }                                                                                                                \
      SOA_HOST_DEVICE SOA_INLINE constexpr byte_size_type alignment() const { return CLASS::alignment; }               \
      SOA_HOST_DEVICE SOA_INLINE CLASS cloneToNewAddress(std::byte* _soa_impl_addr) const {                            \
        return CLASS(_soa_impl_addr, parent_.sizes_);                                                                  \
      }                                                                                                                \
                                                                                                                       \
      /* Pointers to each block */                                                                                     \
      _ITERATE_ON_ALL(_DECLARE_BLOCKS_POINTERS, __VA_ARGS__)                                                           \
                                                                                                                       \
      Metadata& operator=(const Metadata&) = delete;                                                                   \
      Metadata(const Metadata&) = delete;                                                                              \
                                                                                                                       \
      private:                                                                                                         \
        SOA_HOST_DEVICE SOA_INLINE constexpr Metadata(const CLASS& _soa_impl_parent) : parent_(_soa_impl_parent) {}    \
        const CLASS& parent_;                                                                                          \
    };                                                                                                                 \
                                                                                                                       \
    friend Metadata;                                                                                                   \
                                                                                                                       \
    SOA_HOST_DEVICE SOA_INLINE constexpr const Metadata metadata() const { return Metadata(*this); }                   \
    SOA_HOST_DEVICE SOA_INLINE constexpr Metadata metadata() { return Metadata(*this); }                               \
                                                                                                                       \
    _ITERATE_ON_ALL(_DECLARE_LAYOUTS_ACCESSORS, __VA_ARGS__)                                                           \
                                                                                                                       \
    template <std::size_t VIEW_ALIGNMENT, bool VIEW_ALIGNMENT_ENFORCEMENT,                                             \
              bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    struct ConstViewTemplateFreeParams {                                                                               \
      using EDM_CONCATENATE(CLASS, _parametrized) = CLASS<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT>;                 \
                                                                                                                       \
      template <typename LayoutT>                                                                                      \
      using ConstViewFor = typename LayoutT::template ConstViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING>;             \
                                                                                                                       \
      using size_type = cms::soa::size_type;                                                                           \
      using byte_size_type = cms::soa::byte_size_type;                                                                 \
      using AlignmentEnforcement = cms::soa::AlignmentEnforcement;                                                     \
                                                                                                                       \
      template <CMS_SOA_BYTE_SIZE_TYPE, bool, bool, cms::soa::RangeChecking::Mode>                                     \
      friend struct ViewTemplateFreeParams;                                                                            \
                                                                                                                       \
      template <CMS_SOA_BYTE_SIZE_TYPE, bool, bool, cms::soa::RangeChecking::Mode>                                     \
      friend struct ConstViewTemplateFreeParams;                                                                       \
                                                                                                                       \
      constexpr static byte_size_type defaultAlignment = cms::soa::CacheLineSize::defaultSize;                         \
      constexpr static byte_size_type alignment = VIEW_ALIGNMENT;                                                      \
      constexpr static bool alignmentEnforcement = VIEW_ALIGNMENT_ENFORCEMENT;                                         \
      constexpr static byte_size_type conditionalAlignment =                                                           \
          alignmentEnforcement == AlignmentEnforcement::enforced ? alignment : 0;                                      \
      constexpr static bool restrictQualify = RESTRICT_QUALIFY;                                                        \
      constexpr static cms::soa::RangeChecking::Mode rangeChecking = RANGE_CHECKING;                                   \
      /* Helper/friend class allowing SoA by blocks ConstView introspection. */                                        \
      struct Metadata {                                                                                                \
        friend ConstViewTemplateFreeParams;                                                                            \
        using TypeOf_Layout = EDM_CONCATENATE(CLASS, _parametrized);                                                   \
        SOA_HOST_DEVICE SOA_INLINE constexpr std::array<size_type, blocksNumberFlat> size() const {                    \
          return parent_.sizes_;                                                                                       \
        }                                                                                                              \
                                                                                                                       \
        /* Forbid copying to avoid const correctness evasion */                                                        \
        Metadata& operator=(const Metadata&) = delete;                                                                 \
        Metadata(const Metadata&) = delete;                                                                            \
                                                                                                                       \
      private:                                                                                                         \
        SOA_HOST_DEVICE SOA_INLINE constexpr Metadata(const ConstViewTemplateFreeParams& _soa_impl_parent)             \
          : parent_(_soa_impl_parent) {}                                                                               \
        const ConstViewTemplateFreeParams& parent_;                                                                    \
      };                                                                                                               \
                                                                                                                       \
      friend Metadata;                                                                                                 \
      SOA_HOST_DEVICE SOA_INLINE constexpr const Metadata metadata() const { return Metadata(*this); }                 \
                                                                                                                       \
      /* Trivial constuctor */                                                                                         \
      ConstViewTemplateFreeParams() = default;                                                                         \
                                                                                                                       \
      /* Copiable */                                                                                                   \
      ConstViewTemplateFreeParams(ConstViewTemplateFreeParams const&) = default;                                       \
      ConstViewTemplateFreeParams& operator=(ConstViewTemplateFreeParams const&) = default;                            \
                                                                                                                       \
      /* Movable */                                                                                                    \
      ConstViewTemplateFreeParams(ConstViewTemplateFreeParams&&) = default;                                            \
      ConstViewTemplateFreeParams& operator=(ConstViewTemplateFreeParams&&) = default;                                 \
                                                                                                                       \
      /* Trivial destuctor */                                                                                          \
      ~ConstViewTemplateFreeParams() = default;                                                                        \
                                                                                                                       \
      /* Constructor relying on user provided Layout by blocks */                                                      \
      SOA_HOST_ONLY ConstViewTemplateFreeParams(const Metadata::TypeOf_Layout& blocks)                                 \
          : _ITERATE_ON_ALL_COMMA(_DECLARE_MEMBER_CONST_VIEW_CONSTRUCTION_BLOCKS, __VA_ARGS__),                        \
            sizes_{blocks.sizes_} {}                                                                                   \
                                                                                                                       \
      /* Constructor relying on user provided const views for each block */                                            \
      SOA_HOST_DEVICE constexpr ConstViewTemplateFreeParams(                                                           \
            _ITERATE_ON_ALL_COMMA(_DECLARE_CONST_VIEW_CONSTRUCTOR_BLOCKS, __VA_ARGS__))                                \
          : _ITERATE_ON_ALL_COMMA(_INITIALIZE_MEMBER_CONST_VIEW_BLOCKS, __VA_ARGS__){                                  \
              std::size_t idx = 0; _ITERATE_ON_ALL(_DECLARE_CONST_VIEW_SIZES, __VA_ARGS__)}                            \
                                                                                                                       \
      /* Accessors for the const views for each block */                                                               \
      _ITERATE_ON_ALL(_DECLARE_ACCESSORS_CONST_VIEW_BLOCKS, __VA_ARGS__)                                               \
      _ITERATE_ON_ALL(GENERATE_CONST_VIEW_METHODS, __VA_ARGS__)                                                        \
                                                                                                                       \
      private:                                                                                                         \
        _ITERATE_ON_ALL(_DECLARE_MEMBERS_CONST_VIEW_BLOCKS, __VA_ARGS__)                                               \
        std::array<size_type, blocksNumberFlat> sizes_;                                                                \
    };                                                                                                                 \
                                                                                                                       \
    template <bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    using ConstViewTemplate = ConstViewTemplateFreeParams<ALIGNMENT, ALIGNMENT_ENFORCEMENT, RESTRICT_QUALIFY,          \
      RANGE_CHECKING>;                                                                                                 \
                                                                                                                       \
    using ConstView = ConstViewTemplate<cms::soa::RestrictQualify::Default, cms::soa::RangeChecking::Default>;         \
                                                                                                                       \
    template <CMS_SOA_BYTE_SIZE_TYPE VIEW_ALIGNMENT,                                                                   \
              bool VIEW_ALIGNMENT_ENFORCEMENT,                                                                         \
              bool RESTRICT_QUALIFY,                                                                                   \
              cms::soa::RangeChecking::Mode RANGE_CHECKING>                                                            \
      struct ViewTemplateFreeParams                                                                                    \
      : public ConstViewTemplateFreeParams<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT,                                 \
                                           RESTRICT_QUALIFY, RANGE_CHECKING> {                                         \
      using EDM_CONCATENATE(CLASS, _parametrized) = CLASS<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT>;                 \
      template <typename LayoutT>                                                                                      \
      using ViewFor = typename LayoutT::template ViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING>;                       \
      using base_type =                                                                                                \
        ConstViewTemplateFreeParams<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT, RESTRICT_QUALIFY, RANGE_CHECKING>;     \
      using size_type = cms::soa::size_type;                                                                           \
      using byte_size_type = cms::soa::byte_size_type;                                                                 \
      using AlignmentEnforcement = cms::soa::AlignmentEnforcement;                                                     \
                                                                                                                       \
      constexpr static byte_size_type defaultAlignment = cms::soa::CacheLineSize::defaultSize;                         \
      constexpr static byte_size_type alignment = VIEW_ALIGNMENT;                                                      \
      constexpr static bool alignmentEnforcement = VIEW_ALIGNMENT_ENFORCEMENT;                                         \
      constexpr static byte_size_type conditionalAlignment =                                                           \
          alignmentEnforcement == AlignmentEnforcement::enforced ? alignment : 0;                                      \
      constexpr static bool restrictQualify = RESTRICT_QUALIFY;                                                        \
      constexpr static cms::soa::RangeChecking::Mode rangeChecking = RANGE_CHECKING;                                   \
                                                                                                                       \
      template <CMS_SOA_BYTE_SIZE_TYPE, bool, bool, cms::soa::RangeChecking::Mode>                                     \
      friend struct ViewTemplateFreeParams;                                                                            \
      /* Helper/friend class allowing SoA by blocks View introspection. */                                             \
      struct Metadata {                                                                                                \
        friend ViewTemplateFreeParams;                                                                                 \
        using TypeOf_Layout = EDM_CONCATENATE(CLASS, _parametrized);                                                   \
        SOA_HOST_DEVICE SOA_INLINE constexpr std::array<size_type, blocksNumberFlat> size() const {                    \
          return parent_.sizes_;                                                                                       \
        }                                                                                                              \
                                                                                                                       \
        /* Forbid copying to avoid const correctness evasion */                                                        \
        Metadata& operator=(const Metadata&) = delete;                                                                 \
        Metadata(const Metadata&) = delete;                                                                            \
                                                                                                                       \
      private:                                                                                                         \
        SOA_HOST_DEVICE SOA_INLINE constexpr Metadata(const ViewTemplateFreeParams& _soa_impl_parent)                  \
          : parent_(_soa_impl_parent) {}                                                                               \
        const ViewTemplateFreeParams& parent_;                                                                         \
      };                                                                                                               \
                                                                                                                       \
      friend Metadata;                                                                                                 \
      SOA_HOST_DEVICE SOA_INLINE constexpr const Metadata metadata() const { return Metadata(*this); }                 \
      SOA_HOST_DEVICE SOA_INLINE constexpr Metadata metadata() { return Metadata(*this); }                             \
                                                                                                                       \
      /* Trivial constuctor */                                                                                         \
      ViewTemplateFreeParams() = default;                                                                              \
                                                                                                                       \
      /* Copiable */                                                                                                   \
      ViewTemplateFreeParams(ViewTemplateFreeParams const&) = default;                                                 \
      ViewTemplateFreeParams& operator=(ViewTemplateFreeParams const&) = default;                                      \
                                                                                                                       \
      /* Movable */                                                                                                    \
      ViewTemplateFreeParams(ViewTemplateFreeParams&&) = default;                                                      \
      ViewTemplateFreeParams& operator=(ViewTemplateFreeParams&&) = default;                                           \
                                                                                                                       \
      /* Trivial destuctor */                                                                                          \
      ~ViewTemplateFreeParams() = default;                                                                             \
                                                                                                                       \
      /* Constructor relying on user provided Layout by blocks */                                                      \
      SOA_HOST_ONLY ViewTemplateFreeParams(Metadata::TypeOf_Layout& blocks)                                            \
          : base_type{blocks} {}                                                                                       \
                                                                                                                       \
      /* Constructor relying on user provided views for each block */                                                  \
      SOA_HOST_DEVICE constexpr ViewTemplateFreeParams(                                                                \
            _ITERATE_ON_ALL_COMMA(_DECLARE_VIEW_CONSTRUCTOR_BLOCKS, __VA_ARGS__)) :                                    \
        base_type{_ITERATE_ON_ALL_COMMA(_INITIALIZE_MEMBER_VIEW_BLOCKS, __VA_ARGS__)} {}                               \
                                                                                                                       \
      /* Accessors for the views for each block */                                                                     \
      _ITERATE_ON_ALL(_DECLARE_ACCESSORS_VIEW_BLOCKS, __VA_ARGS__)                                                     \
      _ITERATE_ON_ALL(GENERATE_VIEW_METHODS, __VA_ARGS__)                                                              \
                                                                                                                       \
       /* Data members inherited from the ConstView */                                                                 \
    };                                                                                                                 \
    template <bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    using ViewTemplate = ViewTemplateFreeParams<ALIGNMENT, ALIGNMENT_ENFORCEMENT, RESTRICT_QUALIFY, RANGE_CHECKING>;   \
    using View = ViewTemplate<cms::soa::RestrictQualify::Default, cms::soa::RangeChecking::Default>;                   \
                                                                                                                       \
    struct Descriptor {                                                                                                \
      Descriptor() = default;                                                                                          \
                                                                                                                       \
      constexpr explicit Descriptor(View view)                                                                         \
          : buff(std::make_tuple(_ITERATE_ON_ALL_COMMA(_ASSIGN_SPANS_TO_BLOCKS, __VA_ARGS__))) {}                      \
                                                                                                                       \
      static constexpr size_type blocksNumber = CLASS::blocksNumber;                                                   \
      static constexpr size_type blocksNumberFlat = CLASS::blocksNumberFlat;                                           \
      std::tuple< _ITERATE_ON_ALL_COMMA(_DECLARE_DESCRIPTOR_BLOCKS, __VA_ARGS__) > buff;                               \
      static constexpr std::array<std::string_view, blocksNumber> names = {{                                           \
        _ITERATE_ON_ALL_COMMA(_DECLARE_BLOCK_NAME, __VA_ARGS__)}};                                                     \
    };                                                                                                                 \
                                                                                                                       \
    struct ConstDescriptor {                                                                                           \
      ConstDescriptor() = default;                                                                                     \
                                                                                                                       \
      constexpr explicit ConstDescriptor(ConstView const view)                                                         \
          : buff(std::make_tuple(_ITERATE_ON_ALL_COMMA(_ASSIGN_CONST_SPANS_TO_BLOCKS, __VA_ARGS__))) {}                \
                                                                                                                       \
      static constexpr size_type blocksNumber = CLASS::blocksNumber;                                                   \
      static constexpr size_type blocksNumberFlat = CLASS::blocksNumberFlat;                                           \
      std::tuple< _ITERATE_ON_ALL_COMMA(_DECLARE_CONST_DESCRIPTOR_BLOCKS, __VA_ARGS__) > buff;                         \
      static constexpr std::array<std::string_view, blocksNumber> names = {{                                           \
        _ITERATE_ON_ALL_COMMA(_DECLARE_BLOCK_NAME, __VA_ARGS__)}};                                                     \
    };                                                                                                                 \
                                                                                                                       \
    /* Trivial constuctor */                                                                                           \
    constexpr CLASS() : sizes_{}, _ITERATE_ON_ALL_COMMA(_DECLARE_MEMBER_TRIVIAL_CONSTRUCTION_BLOCKS, __VA_ARGS__) {}   \
                                                                                                                       \
    /* Constructor relying on user provided storage and array of sizes */                                              \
    SOA_HOST_ONLY CLASS(std::byte* mem, std::array<size_type, blocksNumberFlat> elements) : sizes_(elements) {         \
      byte_size_type offset = 0;                                                                                       \
      size_type index = 0;                                                                                             \
      _ITERATE_ON_ALL(_DECLARE_MEMBER_CONSTRUCTION_BLOCKS, __VA_ARGS__)                                                \
    }                                                                                                                  \
                                                                                                                       \
    /* Explicit copy constructor and assignment operator */                                                            \
    SOA_HOST_ONLY constexpr CLASS(CLASS const& _soa_impl_other)                                                        \
        : sizes_(_soa_impl_other.sizes_),                                                                              \
          _ITERATE_ON_ALL_COMMA(_DECLARE_BLOCK_MEMBER_COPY_CONSTRUCTION, __VA_ARGS__) {}                               \
                                                                                                                       \
    SOA_HOST_ONLY constexpr CLASS& operator=(CLASS const& _soa_impl_other) {                                           \
      sizes_ = _soa_impl_other.sizes_;                                                                                 \
      _ITERATE_ON_ALL(_DECLARE_BLOCKS_MEMBER_ASSIGNMENT, __VA_ARGS__)                                                  \
      return *this;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* Helper to implement View as derived from ConstView in SoABlocks implementation */                               \
    template <bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    SOA_HOST_DEVICE SOA_INLINE static constexpr ViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING> const_cast_View(        \
      ConstViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING> const& view)  {                                              \
      return ViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING>{                                                           \
        _ITERATE_ON_ALL_COMMA(_DECLARE_CONST_CAST_VIEWS, __VA_ARGS__)};                                                \
    }                                                                                                                  \
                                                                                                                       \
    /*                                                                                                                 \
     * Method for copying the data from a generic ConstView by blocks to a memory blob.                                \
     * Host-only data can be handled by this method.                                                                   \
     */                                                                                                                \
    SOA_HOST_ONLY void deepCopy(ConstView const& view) {                                                               \
      static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(sizes_)>> ==                                        \
                    std::tuple_size_v<std::remove_cvref_t<decltype(view.metadata().size())>>,                          \
                    #CLASS "::deepCopy: mismatching number of blocks");                                                \
      for (std::size_t index = 0; index < sizes_.size(); ++index) {                                                    \
        if (sizes_[index] != view.metadata().size()[index]) {                                                          \
          cms::soa::detail::throwRuntimeError((std::string(#CLASS "::deepCopy: size mismatch for block number ") +     \
                                               std::to_string(index) + ": destination size is " +                      \
                                               std::to_string(sizes_[index]) + ", while source size is " +             \
                                               std::to_string(view.metadata().size()[index])).c_str());                \
          }                                                                                                            \
      }                                                                                                                \
      _ITERATE_ON_ALL(_DEEP_COPY_VIEW_COLUMNS, __VA_ARGS__)                                                            \
    }                                                                                                                  \
                                                                                                                       \
    /*                                                                                                                 \
     * Equivalent method to deepCopy, but the destination memory blob can be smaller than the source.                  \
     * Host-only data can be handled by this method.                                                                   \
     */                                                                                                                \
    SOA_HOST_ONLY void deepCopyTruncated(ConstView const& view) {                                                      \
      static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(sizes_)>> ==                                        \
                    std::tuple_size_v<std::remove_cvref_t<decltype(view.metadata().size())>>,                          \
                    #CLASS "::deepCopyTruncated: mismatching number of blocks");                                       \
      for (std::size_t index = 0; index < sizes_.size(); ++index) {                                                    \
        if (sizes_[index] > view.metadata().size()[index]) {                                                           \
          cms::soa::detail::throwRuntimeError((std::string(#CLASS "::deepCopyTruncated: dst larger for block number ")+\
                                               std::to_string(index) + ": destination size is " +                      \
                                               std::to_string(sizes_[index]) + ", while source size is " +             \
                                               std::to_string(view.metadata().size()[index])).c_str());                \
          }                                                                                                            \
      }                                                                                                                \
      _ITERATE_ON_ALL(_DEEP_COPY_TRUNCATED_VIEW_COLUMNS, __VA_ARGS__)                                                  \
    }                                                                                                                  \
                                                                                                                       \
                                                                                                                       \
    /* ROOT read streamer */                                                                                           \
    template <typename T>                                                                                              \
    void ROOTReadStreamer(T & onfile) {                                                                                \
      _ITERATE_ON_ALL(_STREAMER_READ_SOA_BLOCK_DATA_MEMBER, __VA_ARGS__)                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* ROOT allocation cleanup */                                                                                      \
    void ROOTStreamerCleaner() {                                                                                       \
      /* This function should only be called from the PortableCollection ROOT streamer */                              \
      _ITERATE_ON_ALL(_ROOT_FREE_SOA_BLOCK_COLUMN_OR_SCALAR, __VA_ARGS__)                                              \
    }                                                                                                                  \
                                                                                                                       \
    private:                                                                                                           \
      /* Data members */                                                                                               \
      std::array<size_type, blocksNumberFlat> sizes_;                                                                  \
      _ITERATE_ON_ALL(_DECLARE_MEMBERS_BLOCKS, __VA_ARGS__)                                                            \
  }; \
  // clang-format on

#endif  // DataFormats_SoATemplate_interface_SoABlocks_h
