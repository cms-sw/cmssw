#ifndef DataFormats_SoATemplate_interface_SoALayout_h
#define DataFormats_SoATemplate_interface_SoALayout_h

/*
 * Structure-of-Arrays template with "columns" and "scalars", defined through preprocessor macros,
 * with compile-time size and alignment, and accessors to the "rows" and "columns".
 */

#include <array>
#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "FWCore/Reflection/interface/reflex.h"

namespace cms::soa {

  /* Traits for the different column type scenarios */
  /* Value traits passes the class as is in the case of column type and return
   * an empty class with functions returning non-scalar as accessors. */
  template <class C, SoAColumnType COLUMN_TYPE>
  struct ConstValueTraits : public C {
    using C::C;
  };

  template <class C>
  struct ConstValueTraits<C, SoAColumnType::scalar> {
    // Just take to SoAValue type to generate the right constructor.
    SOA_HOST_DEVICE SOA_INLINE ConstValueTraits(size_type, const typename C::valueType*) {}
    SOA_HOST_DEVICE SOA_INLINE ConstValueTraits(size_type, const typename C::Params&) {}
    SOA_HOST_DEVICE SOA_INLINE ConstValueTraits(size_type, const typename C::ConstParams&) {}
    // Any attempt to do anything with the "scalar" value a const element will fail.
  };

  /* Helper to extract the column type from a ConstValue type
   * and so to avoid commas inside macros. */
  template <typename C>
  struct ColumnTypeOf;

  template <SoAColumnType CT, typename T, byte_size_type ALIGNMENT, bool RESTRICT>
  struct ColumnTypeOf<SoAConstValue<CT, T, ALIGNMENT, RESTRICT>> {
    static constexpr SoAColumnType value = CT;
  };

  template <typename C>
  using ConstValueTraitsFromC = cms::soa::ConstValueTraits<C, ColumnTypeOf<C>::value>;
}  // namespace cms::soa
// namespace cms::soa

// -------- MACROS FOR GENERATING SOA LAYOUT --------

#define _COUNT_SOA_METHODS_IMPL(VALUE_TYPE, CPP_TYPE, NAME, ARGS, DATA) \
  BOOST_PP_IF(BOOST_PP_EQUAL(VALUE_TYPE, _VALUE_TYPE_METHOD), DATA++;, BOOST_PP_EMPTY())

#define _COUNT_SOA_METHODS(R, DATA, TYPE_NAME) \
  BOOST_PP_EXPAND(_COUNT_SOA_METHODS_IMPL BOOST_PP_TUPLE_PUSH_BACK(TYPE_NAME, DATA))

#define _COUNT_SOA_CONST_METHODS_IMPL(VALUE_TYPE, CPP_TYPE, NAME, ARGS, DATA) \
  BOOST_PP_IF(BOOST_PP_EQUAL(VALUE_TYPE, _VALUE_TYPE_CONST_METHOD), DATA++;, BOOST_PP_EMPTY())

#define _COUNT_SOA_CONST_METHODS(R, DATA, TYPE_NAME) \
  BOOST_PP_EXPAND(_COUNT_SOA_CONST_METHODS_IMPL BOOST_PP_TUPLE_PUSH_BACK(TYPE_NAME, DATA))

// clang-format off
#define _DECLARE_SOA_STREAM_INFO(DATA, SPEC)                                                       \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                \
    cms::soa::detail::PrintColumn<_SOA_CAT(typename Metadata::ParametersTypeOf_, _C_NAME(SPEC))>{} \
    (_soa_impl_os, BOOST_PP_STRINGIZE(_C_NAME(SPEC)), _soa_impl_offset, elements_, alignment);)
// clang-format on

/**
 * Metadata member computing column pitch
 */
// clang-format off
#define _DEFINE_METADATA_MEMBERS_IMPL(VALUE_TYPE, CPP_TYPE, NAME)                                                      \
  _APPLY_FOR_SCALAR((VALUE_TYPE),                                                                                      \
    constexpr static cms::soa::SoAColumnType _SOA_CAT(ColumnTypeOf_, NAME) = cms::soa::SoAColumnType::scalar;          \
    using _SOA_CAT(ParametersTypeOf_, NAME) =                                                                          \
      cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, CPP_TYPE>;                                          \
    SOA_HOST_DEVICE SOA_INLINE                                                                                         \
    _SOA_CAT(ParametersTypeOf_, NAME) _SOA_CAT(parametersOf_, NAME)() const {                                          \
      return _SOA_CAT(ParametersTypeOf_, NAME)                                                                         \
             (reinterpret_cast<cms::soa::detail::EnumTraits<CPP_TYPE>::type*>(parent_._SOA_CAT(NAME, _)));             \
    })                                                                                                                 \
  _APPLY_FOR_COLUMN((VALUE_TYPE),                                                                                      \
    constexpr static cms::soa::SoAColumnType _SOA_CAT(ColumnTypeOf_, NAME) = cms::soa::SoAColumnType::column;          \
    using _SOA_CAT(ParametersTypeOf_, NAME) =                                                                          \
      cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, CPP_TYPE>;                                          \
    SOA_HOST_DEVICE SOA_INLINE                                                                                         \
    _SOA_CAT(ParametersTypeOf_, NAME) _SOA_CAT(parametersOf_, NAME)() const {                                          \
      return _SOA_CAT(ParametersTypeOf_, NAME)                                                                         \
             (reinterpret_cast<cms::soa::detail::EnumTraits<CPP_TYPE>::type*>(parent_._SOA_CAT(NAME, _)));             \
    })                                                                                                                 \
  _APPLY_FOR_EIGEN((VALUE_TYPE),                                                                                       \
    constexpr static cms::soa::SoAColumnType _SOA_CAT(ColumnTypeOf_, NAME) = cms::soa::SoAColumnType::eigen;           \
    using _SOA_CAT(ParametersTypeOf_, NAME) =                                                                          \
      cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, CPP_TYPE>;                                           \
    SOA_HOST_DEVICE SOA_INLINE                                                                                         \
    _SOA_CAT(ParametersTypeOf_, NAME) _SOA_CAT(parametersOf_, NAME)() const {                                          \
      return _SOA_CAT(ParametersTypeOf_, NAME) (parent_._SOA_CAT(NAME, _),parent_._SOA_CAT(NAME, Stride_));            \
    })                                                                                                                 \
  _APPLY_FOR_ALL_COLUMN_TYPES((VALUE_TYPE),                                                                            \
    SOA_HOST_DEVICE SOA_INLINE auto* _SOA_CAT(addressOf_, NAME)() {                                                    \
      return parent_.metadata()._SOA_CAT(parametersOf_, NAME)().addr_;                                                 \
    }                                                                                                                  \
    SOA_HOST_DEVICE SOA_INLINE const auto* _SOA_CAT(addressOf_, NAME)() const {                                        \
      return parent_.metadata()._SOA_CAT(parametersOf_, NAME)().addr_;                                                 \
    }                                                                                                                  \
    SOA_HOST_DEVICE SOA_INLINE byte_size_type _SOA_CAT(NAME, Pitch()) const {                                          \
      return cms::soa::detail::ComputePitch<_SOA_CAT(ParametersTypeOf_, NAME)>{}(                                      \
          parent_.elements_, ParentClass::alignment);                                                                  \
    })
// clang-format on

#define _DEFINE_METADATA_MEMBERS(R, DATA, SPEC) \
  _DEFINE_METADATA_MEMBERS_IMPL(_C_KIND(SPEC), _C_CPP_TYPE(SPEC), _C_NAME(SPEC))

/**
 * Declare the spans of the const descriptor data member 
 */
// clang-format off
#define _DECLARE_CONST_DESCRIPTOR_SPANS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC ,                   \
    (cms::soa::detail::ConstSpanType<typename  Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))>))
// clang-format on

/**
 * Declare const descriptor parameter types 
 */
// clang-format off
#define _DECLARE_CONST_DESCRIPTOR_PARAMETER_TYPES(R, DATA, SPEC)                                                  \
  _APPLY_FOR_SCALAR(SPEC, (cms::soa::SoAConstParametersImpl<cms::soa::SoAColumnType::scalar, _C_CPP_TYPE(SPEC)>)) \
  _APPLY_FOR_COLUMN(SPEC, (cms::soa::SoAConstParametersImpl<cms::soa::SoAColumnType::column, _C_CPP_TYPE(SPEC)>)) \
  _APPLY_FOR_EIGEN(SPEC,  (cms::soa::SoAConstParametersImpl<cms::soa::SoAColumnType::eigen, _C_CPP_TYPE(SPEC)>)) \
// clang-format on

/**
 * Declare descriptor parameter types 
 */
// clang-format off
#define _DECLARE_DESCRIPTOR_PARAMETER_TYPES(R, DATA, SPEC)                                                   \
  _APPLY_FOR_SCALAR(SPEC, (cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, _C_CPP_TYPE(SPEC)>)) \
  _APPLY_FOR_COLUMN(SPEC, (cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, _C_CPP_TYPE(SPEC)>)) \
  _APPLY_FOR_EIGEN(SPEC,  (cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, _C_CPP_TYPE(SPEC)>)) \
  // clang-format on

// clang-format off
#define _ASSIGN_PARAMETER_TO_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC , (view.metadata()._SOA_CAT(parametersOf_, _C_NAME(SPEC))()))
// clang-format on

/**
 * Declare the spans of the descriptor data member 
 */
// clang-format off
#define _DECLARE_DESCRIPTOR_SPANS(R, DATA, SPEC)                                                     \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC ,                                                                 \
    (cms::soa::detail::SpanType<typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))>))
// clang-format on

/**
 * Build the spans of the (const) descriptor from a (const) view 
 */
// clang-format off
#define _ASSIGN_SPAN_TO_COLUMNS(R, DATA, SPEC)                                                   \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC ,                                                             \
    (cms::soa::detail::getSpanToColumn(view.metadata()._SOA_CAT(parametersOf_, _C_NAME(SPEC))(), \
                                                                    view.metadata().size(),      \
                                                                    alignment)))
// clang-format on

#define _DECLARE_COLUMN_TYPE(R, DATA, SPEC)                  \
  _APPLY_FOR_SCALAR(SPEC, (cms::soa::SoAColumnType::scalar)) \
  _APPLY_FOR_COLUMN(SPEC, (cms::soa::SoAColumnType::column)) \
  _APPLY_FOR_EIGEN(SPEC, (cms::soa::SoAColumnType::eigen))

/*
 * Names of the columns, in the same order as the descriptors of each column
 */
#define _DECLARE_COLUMN_NAME_IMPL(VALUE_TYPE, CPP_TYPE, NAME, ARGS) \
  BOOST_PP_IF(BOOST_PP_GREATER(VALUE_TYPE, _VALUE_LAST_COLUMN_TYPE), BOOST_PP_EMPTY(), (BOOST_PP_STRINGIZE(NAME)))

#define _DECLARE_COLUMN_NAME(R, DATA, TYPE_NAME) BOOST_PP_EXPAND(_DECLARE_COLUMN_NAME_IMPL TYPE_NAME)

// clang-format off
#define _DECLARE_MEMBER_TRIVIAL_CONSTRUCTION(R, DATA, SPEC)                  \
  _APPLY_FOR_SCALAR(SPEC, (_SOA_CAT(_C_NAME(SPEC), _)(nullptr)))             \
  _APPLY_FOR_COLUMN(SPEC, (_SOA_CAT(_C_NAME(SPEC), _)(nullptr)))             \
  _APPLY_FOR_EIGEN(SPEC,  (_SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_)(0)) \
                          (_SOA_CAT(_C_NAME(SPEC), _)(nullptr))              \
                          (_SOA_CAT(_C_NAME(SPEC), Stride_)(0))) \
  // clang-format on

// clang-format off
#define _DECLARE_MEMBER_COPY_CONSTRUCTION(R, DATA, SPEC)                                                       \
  _APPLY_FOR_SCALAR(SPEC, (_SOA_CAT(_C_NAME(SPEC), _){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), _)}))            \
  _APPLY_FOR_COLUMN(SPEC, (_SOA_CAT(_C_NAME(SPEC), _){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), _)}))            \
  _APPLY_FOR_EIGEN(SPEC,  (_SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_){                                      \
                                       _soa_impl_other._SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_)})         \
                          (_SOA_CAT(_C_NAME(SPEC), _){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), _)})             \
                          (_SOA_CAT(_C_NAME(SPEC), Stride_){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), Stride_)}) \
                          (_SOA_CAT(_C_NAME(SPEC), Rows_){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), Rows_)})     \
                          (_SOA_CAT(_C_NAME(SPEC), Cols_){_soa_impl_other._SOA_CAT(_C_NAME(SPEC), Cols_)}))
// clang-format on

// clang-format off
#define _DECLARE_MEMBER_ASSIGNMENT(R, DATA, SPEC)                                                              \
  _APPLY_FOR_SCALAR(SPEC, _SOA_CAT(_C_NAME(SPEC), _) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), _);)            \
  _APPLY_FOR_COLUMN(SPEC, _SOA_CAT(_C_NAME(SPEC), _) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), _);)            \
  _APPLY_FOR_EIGEN(SPEC,  _SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_) =                                      \
                              _soa_impl_other._SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_);                   \
                          _SOA_CAT(_C_NAME(SPEC), _) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), _);             \
                          _SOA_CAT(_C_NAME(SPEC), Stride_) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), Stride_); \
                          _SOA_CAT(_C_NAME(SPEC), Rows_) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), Rows_);     \
                          _SOA_CAT(_C_NAME(SPEC), Cols_) = _soa_impl_other._SOA_CAT(_C_NAME(SPEC), Cols_);)
// clang-format on

/**
 * Declare the const_cast version of the columns
 * This is used to convert a ConstView into a View
 */
#define _DECLARE_CONST_CAST_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(                     \
      SPEC, (cms::soa::const_cast_SoAParametersImpl(view.metadata()._SOA_CAT(parametersOf_, _C_NAME(SPEC))())))

/**
 * Declare the value_element data members
 */
#define _DEFINE_VALUE_ELEMENT_MEMBERS(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, _C_CPP_TYPE(SPEC) _C_NAME(SPEC);)

/**
 * List of data members in the value_element constructor arguments
 */
#define _VALUE_ELEMENT_CTOR_ARGS(R, DATA, SPEC) _APPLY_FOR_NON_SCALAR(SPEC, (_C_CPP_TYPE(SPEC) _C_NAME(SPEC)))
/**
 * List-initalise the value_element data members
 */

#define _VALUE_ELEMENT_INITIALIZERS(R, DATA, SPEC) _APPLY_FOR_NON_SCALAR(SPEC, (_C_NAME(SPEC){_C_NAME(SPEC)}))

/**
 * Freeing of the ROOT-allocated column or scalar buffer
 */
#define _ROOT_FREE_SOA_COLUMN_OR_SCALAR(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, delete[] _SOA_CAT(_C_NAME(SPEC), _); _SOA_CAT(_C_NAME(SPEC), _) = nullptr;)

/**
 * Computation of the column or scalar pointer location in the memory layout (at SoA construction time)
 */
// clang-format off
#define _ASSIGN_SOA_COLUMN_OR_SCALAR(R, DATA, SPEC)                                                                    \
  _APPLY_FOR_SCALAR(SPEC,                                                                                              \
    _SOA_CAT(_C_NAME(SPEC), _) = reinterpret_cast<cms::soa::detail::EnumTraits<_C_CPP_TYPE(SPEC)>::                    \
                                                      value_type*>(_soa_impl_curMem);                                  \
    _soa_impl_curMem += cms::soa::alignSize(sizeof(_C_CPP_TYPE(SPEC)), alignment);)                                    \
  _APPLY_FOR_COLUMN(SPEC,                                                                                              \
    _SOA_CAT(_C_NAME(SPEC), _) = reinterpret_cast<cms::soa::detail::EnumTraits<_C_CPP_TYPE(SPEC)>::                    \
                                                      value_type*>(_soa_impl_curMem);                                  \
      _soa_impl_curMem += cms::soa::alignSize(elements_ * sizeof(_C_CPP_TYPE(SPEC)), alignment);)                      \
  _APPLY_FOR_EIGEN(SPEC,                                                                                               \
    _SOA_CAT(_C_NAME(SPEC), Stride_) = cms::soa::alignSize(elements_ * sizeof(_C_CPP_TYPE(SPEC)::Scalar), alignment)   \
                                                               / sizeof(_C_CPP_TYPE(SPEC)::Scalar);                    \
    _SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_) = _SOA_CAT(_C_NAME(SPEC), Stride_)                                   \
                                         * _C_CPP_TYPE(SPEC)::RowsAtCompileTime * _C_CPP_TYPE(SPEC)::ColsAtCompileTime;\
    _SOA_CAT(_C_NAME(SPEC), Rows_) = _C_CPP_TYPE(SPEC)::RowsAtCompileTime;                                             \
    _SOA_CAT(_C_NAME(SPEC), Cols_) = _C_CPP_TYPE(SPEC)::ColsAtCompileTime;                                             \
    _SOA_CAT(_C_NAME(SPEC), _) = reinterpret_cast<_C_CPP_TYPE(SPEC)::Scalar*>(_soa_impl_curMem);                       \
      _soa_impl_curMem += cms::soa::alignSize(elements_ * sizeof(_C_CPP_TYPE(SPEC)::Scalar), alignment)                \
                          * _C_CPP_TYPE(SPEC)::RowsAtCompileTime * _C_CPP_TYPE(SPEC)::ColsAtCompileTime; )             \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                                    \
    if constexpr (alignmentEnforcement == AlignmentEnforcement::enforced)                                              \
      cms::soa::detail::checkAlignment(_SOA_CAT(_C_NAME(SPEC), _), alignment,                                          \
                                      "In layout constructor: misaligned column: " BOOST_PP_STRINGIZE(_C_NAME(SPEC)));)   
  // clang-format on

/**
 * Computation of the column or scalar size for SoA size computation
 */
// clang-format off
#define _ACCUMULATE_SOA_ELEMENT(R, DATA, SPEC)                                                                      \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                                 \
      _soa_impl_ret +=                                                                                              \
      cms::soa::detail::ComputePitch<_SOA_CAT(typename Metadata::ParametersTypeOf_, _C_NAME(SPEC))>{}(elements,     \
                                                                                                      alignment));
// clang-format on

/**
 * Direct access to column pointer and indexed access
 * TODO: EIGEN implementation is missing, needs to be added
 */
// clang-format off
#define _DECLARE_SOA_ACCESSOR_IMPL(R, DATA, SPEC)                                                          \
  _APPLY_FOR_SCALAR(SPEC,                                                                                  \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC)& _C_NAME(SPEC)() { return *_SOA_CAT(_C_NAME(SPEC), _); }) \
  _APPLY_FOR_COLUMN(SPEC,                                                                                  \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC)* _C_NAME(SPEC)() { return _SOA_CAT(_C_NAME(SPEC), _); }   \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC)& _C_NAME(SPEC)(size_type _soa_impl_index) {               \
        return _SOA_CAT(_C_NAME(SPEC), _)[_soa_impl_index]; })
// clang-format on

/**
 * Direct access to column pointer (const) and indexed access.
 */
// clang-format off
#define _DECLARE_SOA_CONST_ACCESSOR(R, DATA, SPEC)                                                          \
  _APPLY_FOR_SCALAR(SPEC,                                                                                   \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC) NAME() const { return *(_SOA_CAT(_C_NAME(SPEC), _)); })    \
  _APPLY_FOR_COLUMN(SPEC,                                                                                   \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC) const* NAME() const { return _SOA_CAT(_C_NAME(SPEC), _); } \
    SOA_HOST_DEVICE SOA_INLINE _C_CPP_TYPE(SPEC) NAME(size_type _soa_impl_index) const {                    \
      return *(_SOA_CAT(_C_NAME(SPEC), _) + _soa_impl_index);})                                             \
  _APPLY_FOR_EIGEN(SPEC,                                                                                    \
    SOA_HOST_DEVICE SOA_INLINE                                                                              \
      _C_CPP_TYPE(SPEC)::Scalar const* _C_NAME(SPEC)() const { return _SOA_CAT(_C_NAME(SPEC), _); }         \
    SOA_HOST_DEVICE SOA_INLINE                                                                              \
      size_type _SOA_CAT(_C_NAME(SPEC), Stride)() { return _SOA_CAT(_C_NAME(SPEC), Stride_); })
// clang-format on

/**
 * SoA member ROOT streamer read (column pointers).
 */
// clang-format off
#define _STREAMER_READ_SOA_DATA_MEMBER(R, DATA, SPEC)                                                                  \
  if (onfile._SOA_CAT(_C_NAME(SPEC), _) != nullptr) {                                                                  \
    _APPLY_FOR_SCALAR(SPEC,                                                                                            \
      memcpy(_SOA_CAT(_C_NAME(SPEC), _), onfile._SOA_CAT(_C_NAME(SPEC), _), sizeof(_C_CPP_TYPE(SPEC)));)               \
    _APPLY_FOR_COLUMN(SPEC,                                                                                            \
      memcpy(_SOA_CAT(_C_NAME(SPEC), _),                                                                               \
             onfile._SOA_CAT(_C_NAME(SPEC), _), sizeof(_C_CPP_TYPE(SPEC)) * onfile.elements_);)                        \
    _APPLY_FOR_EIGEN(SPEC,                                                                                             \
      const int rows = onfile._SOA_CAT(_C_NAME(SPEC), Rows_);                                                          \
      const int cols = onfile._SOA_CAT(_C_NAME(SPEC), Cols_);                                                          \
      if((rows * cols) > 0 && (rows != _C_CPP_TYPE(SPEC)::RowsAtCompileTime || cols != _C_CPP_TYPE(SPEC)::ColsAtCompileTime)){  \
        cms::soa::detail::throwRuntimeError(("Incompatible eigen column dimensions. On file: "                         \
                                              + std::to_string(rows) + "x" + std::to_string(cols) + ", expected: "     \
                                              + std::to_string(_C_CPP_TYPE(SPEC)::RowsAtCompileTime) + "x"             \
                                              + std::to_string(_C_CPP_TYPE(SPEC)::ColsAtCompileTime)).c_str());        \
      }                                                                                                                \
      if(_SOA_CAT(_C_NAME(SPEC), Stride_) == onfile._SOA_CAT(_C_NAME(SPEC), Stride_)) {                                \
        memcpy(_SOA_CAT(_C_NAME(SPEC), _), onfile._SOA_CAT(_C_NAME(SPEC), _),                                          \
               sizeof(_C_CPP_TYPE(SPEC)::Scalar) * _SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_));                     \
      } else {                                                                                                         \
        for (int i = 0; i < _C_CPP_TYPE(SPEC)::RowsAtCompileTime * _C_CPP_TYPE(SPEC)::ColsAtCompileTime; ++i) {        \
          memcpy(_SOA_CAT(_C_NAME(SPEC), _) + i * _SOA_CAT(_C_NAME(SPEC), Stride_),                                    \
                   onfile._SOA_CAT(_C_NAME(SPEC), _) + i * onfile._SOA_CAT(_C_NAME(SPEC), Stride_),                    \
                   sizeof(_C_CPP_TYPE(SPEC)::Scalar) * onfile.elements_);                                              \
        }                                                                                                              \
      })                                                                                                               \
  } else {                                                                                                             \
    _APPLY_FOR_SCALAR(SPEC,                                                                                            \
      memset(_SOA_CAT(_C_NAME(SPEC), _), 0x00, sizeof(_C_CPP_TYPE(SPEC)));)                                            \
    _APPLY_FOR_COLUMN(SPEC,                                                                                            \
      memset(_SOA_CAT(_C_NAME(SPEC), _), 0x00, sizeof(_C_CPP_TYPE(SPEC)) * onfile.elements_);)                         \
    _APPLY_FOR_EIGEN(SPEC,                                                                                             \
      memset(_SOA_CAT(_C_NAME(SPEC), _), 0x00,                                                                         \
             sizeof(_C_CPP_TYPE(SPEC)::Scalar) * _SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_));)                      \
    }
// clang-format on

// clang-format off
#define _DECLARE_SOA_DATA_MEMBER_IMPL(VALUE_TYPE, CPP_TYPE, NAME)                                                      \
  _APPLY_FOR_SCALAR((VALUE_TYPE),                                                                                      \
    cms::soa::detail::EnumTraits<CPP_TYPE>::value_type* _SOA_CAT(NAME, _) EDM_REFLEX_SIZE(scalar_) = nullptr;)         \
  _APPLY_FOR_COLUMN((VALUE_TYPE),                                                                                      \
    cms::soa::detail::EnumTraits<CPP_TYPE>::value_type* _SOA_CAT(NAME, _) EDM_REFLEX_SIZE(elements_) = nullptr;)       \
  _APPLY_FOR_EIGEN((VALUE_TYPE),                                                                                       \
    size_type _SOA_CAT(NAME, ElementsWithPadding_) = 0; /* For ROOT serialization */                                   \
    CPP_TYPE::Scalar * _SOA_CAT(NAME, _) EDM_REFLEX_SIZE(_SOA_CAT(NAME, ElementsWithPadding_)) = nullptr;              \
    byte_size_type _SOA_CAT(NAME, Stride_) = 0;                                                                        \
    int _SOA_CAT(NAME, Rows_) = 0;                                                                                     \
    int _SOA_CAT(NAME, Cols_) = 0;)
// clang-format on

#define _DECLARE_SOA_DATA_MEMBER(R, DATA, SPEC) \
  _DECLARE_SOA_DATA_MEMBER_IMPL(_C_KIND(SPEC), _C_CPP_TYPE(SPEC), _C_NAME(SPEC))

// clang-format off
#define _COPY_VIEW_COLUMNS(R, DATA, SPEC)                                          \
  _APPLY_FOR_SCALAR(SPEC,                                                          \
                    memcpy(_SOA_CAT(this->metadata().addressOf_, _C_NAME(SPEC))(), \
                           _SOA_CAT(view.metadata().addressOf_, _C_NAME(SPEC))(),  \
                           sizeof(_C_CPP_TYPE(SPEC)));)                            \
  _APPLY_FOR_COLUMN(SPEC,                                                          \
                    memcpy(_SOA_CAT(this->metadata().addressOf_, _C_NAME(SPEC))(), \
                           _SOA_CAT(view.metadata().addressOf_, _C_NAME(SPEC))(),  \
                           view.metadata().size() * sizeof(_C_CPP_TYPE(SPEC)));)   \
  _APPLY_FOR_EIGEN(SPEC,                                                           \
                   memcpy(_SOA_CAT(this->metadata().addressOf_, _C_NAME(SPEC))(),  \
                          _SOA_CAT(view.metadata().addressOf_, _C_NAME(SPEC))(),   \
                          _SOA_CAT(_C_NAME(SPEC), ElementsWithPadding_) * sizeof(_C_CPP_TYPE(SPEC)::Scalar));)
// clang-format on

// -------- MACROS FOR GENERATING SOA VIEWS --------

/**
 * Member types aliasing for referencing by name
 *
 * CAST should be a function used to convert
 *   parent_.LOCAL_NAME ## Parameters_
 * to
 *   ParametersTypeOf_ ## LOCAL_NAME                (for a View)
 * or
 *   ParametersTypeOf_ ## LOCAL_NAME :: ConstType   (for a ConstView)
 * or empty, if no conversion is necessary.
 */
// clang-format off
#define _DECLARE_VIEW_MEMBER_TYPE_ALIAS(R, CAST, SPEC)                              \
_APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                   \
  using _SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)) =                                \
      typename TypeOf_Layout::Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)); \
  using _SOA_CAT(TypeOf_, _C_NAME(SPEC)) = _C_CPP_TYPE(SPEC);                       \
  constexpr static cms::soa::SoAColumnType _SOA_CAT(ColumnTypeOf_, _C_NAME(SPEC)) = \
      TypeOf_Layout::Metadata::_SOA_CAT(ColumnTypeOf_, _C_NAME(SPEC));              \
  SOA_HOST_DEVICE SOA_INLINE                                                        \
  const auto _SOA_CAT(parametersOf_, _C_NAME(SPEC))() const {                       \
    return CAST(parent_._SOA_CAT(_C_NAME(SPEC), Parameters_));                      \
  };)
// clang-format on

/**
 * Member type const pointers for referencing by name
 */
#define _DECLARE_VIEW_MEMBER_CONST_POINTERS(R, DATA, SPEC)                                \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                       \
    SOA_HOST_DEVICE SOA_INLINE auto const* _SOA_CAT(addressOf_, _C_NAME(SPEC))() const {  \
      return parent_._SOA_CAT(_C_NAME(SPEC), Parameters_).addr_;                          \
    };)

/**
 * Assign the value of the records to the column parameters.
 */
#define _STRUCT_ELEMENT_INITIALIZERS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                 \
    (_SOA_CAT(_C_NAME(SPEC), _){parent_.metadata()._SOA_CAT(parametersOf_, _C_NAME(SPEC))()}))

/**
 * Generator of accessors for (const) view Metarecords subclass.
 */
#define _CONST_ACCESSORS_STRUCT_MEMBERS(R, DATA, SPEC)                                              \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                 \
    std::tuple<typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))::ConstType, size_type> \
    _C_NAME(SPEC)() const {                                                                         \
      return std::make_tuple(_SOA_CAT(_C_NAME(SPEC), _), parent_.elements_);                        \
    })

/**
 * Generator of members for (const) view Metarecords subclass.
 */
#define _DECLARE_STRUCT_CONST_DATA_MEMBER(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                      \
    typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))::ConstType _SOA_CAT(_C_NAME(SPEC), _);)

/**
 * Generator of member initialization from constructor.
 * We use a lambda with auto return type to handle multiple possible return types.
 */
// clang-format off
#define _DECLARE_VIEW_MEMBER_INITIALIZERS(R, DATA, SPEC)                                      \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                           \
    (_SOA_CAT(_C_NAME(SPEC), Parameters_)([&]() -> auto {                                     \
      auto params = layout.metadata()._SOA_CAT(parametersOf_, _C_NAME(SPEC))();               \
      if constexpr (alignmentEnforcement == AlignmentEnforcement::enforced)                   \
        cms::soa::detail::checkAlignment(params.data(), alignment,                            \
          "In constructor by layout: misaligned column: " BOOST_PP_STRINGIZE(_C_NAME(SPEC))); \
      return params;                                                                          \
    }())))
// clang-format on

/**
 * Generator of parameters for (const) view Metarecords subclass.
 */
#define _DECLARE_CONST_VIEW_CONSTRUCTOR_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                            \
    (std::tuple<typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))::ConstType, size_type> _C_NAME(SPEC)))

// clang-format off
#define _INITIALIZE_CONST_VIEW_PARAMETERS_AND_SIZE(R, DATA, SPEC)                                                      \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                                    \
    if (not readyToSet) {                                                                                              \
      elements_ = std::get<1>(_C_NAME(SPEC));                                                                          \
      readyToSet = true;                                                                                               \
    }                                                                                                                  \
    if (elements_ != std::get<1>(_C_NAME(SPEC))) {                                                                     \
      cms::soa::detail::throwRuntimeError(                                                                             \
                        "In constructor by column pointers: number of elements not equal for every column: "           \
                        BOOST_PP_STRINGIZE(_C_NAME(SPEC)));}                                                           \
    if constexpr (alignmentEnforcement == AlignmentEnforcement::enforced) {                                            \
      cms::soa::detail::checkAlignment(std::get<0>(_C_NAME(SPEC)).data(), alignment,                                   \
                        "In constructor by column: misaligned column: " BOOST_PP_STRINGIZE(_C_NAME(SPEC)));}           \
  /* For EIGEN columns we additionally check the stride */                                                             \
  _APPLY_FOR_EIGEN(SPEC,                                                                                               \
    if (cms::soa::alignSize(elements_ * sizeof(_C_CPP_TYPE(SPEC)::Scalar), alignment)                                  \
                            / sizeof(_C_CPP_TYPE(SPEC)::Scalar) != std::get<0>(_C_NAME(SPEC)).stride_) {               \
      cms::soa::detail::throwRuntimeError("In constructor by column pointers: stride not equal between eigen columns: "\
                                          BOOST_PP_STRINGIZE(_C_NAME(SPEC)));})                                        \
    _SOA_CAT(_C_NAME(SPEC), Parameters_) = std::get<0>(_C_NAME(SPEC));) \
// clang-format on

/**
 * Generator of view member list.
 */
#define _DECLARE_VIEW_OTHER_MEMBER_LIST(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(                         \
      SPEC, (cms::soa::const_cast_SoAParametersImpl(other._SOA_CAT(_C_NAME(SPEC), Parameters_))))

/**
 * Generator of parameters for (const) element subclass (expanded comma separated).
 */
#define _DECLARE_CONST_VIEW_ELEMENT_VALUE_ARG(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC,                                \
    (const typename _SOA_CAT(Metadata::ParametersTypeOf_, _C_NAME(SPEC))::ConstType _C_NAME(SPEC)))

/**
 * Generator of member initialization for constructor of element subclass
 */
#define _DECLARE_VIEW_CONST_ELEM_MEMBER_INIT(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, (_SOA_CAT(_C_NAME(SPEC), _)(DATA, _C_NAME(SPEC))))

/**
 * Declaration of the members accessors of the const element subclass
 */
// clang-format off
#define _DECLARE_VIEW_CONST_ELEMENT_ACCESSOR(R, DATA, SPEC)                                              \
  _APPLY_FOR_NON_SCALAR(SPEC,                                                                            \
    SOA_HOST_DEVICE SOA_INLINE                                                                           \
    const SoAConstValue<_SOA_CAT(Metadata::ColumnTypeOf_, _C_NAME(SPEC)), _C_CPP_TYPE(SPEC)>::RefToConst \
    _C_NAME(SPEC)() const {                                                                              \
      return _SOA_CAT(_C_NAME(SPEC), _)();                                                               \
    })
// clang-format on

/**
 * Declaration of the private members of the const element subclass
 */
// clang-format off
#define _DECLARE_VIEW_CONST_ELEMENT_VALUE_MEMBER(R, DATA, SPEC)                                           \
  _APPLY_FOR_NON_SCALAR(SPEC,                                                                             \
    const cms::soa::ConstValueTraitsFromC<SoAConstValue<_SOA_CAT(Metadata::ColumnTypeOf_, _C_NAME(SPEC)), \
                                          _C_CPP_TYPE(SPEC)>>_SOA_CAT(_C_NAME(SPEC), _);)
// clang-format on

/**
 * Parameters passed to const element subclass constructor in operator[]
 */
#define _DECLARE_VIEW_CONST_ELEMENT_CONSTR_CALL(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, (_SOA_CAT(_C_NAME(SPEC), Parameters_)))

/**
 * Direct access to column pointer (const) and indexed access.
 */
// clang-format off
#define _DECLARE_VIEW_SOA_CONST_ACCESSOR_IMPL(VALUE_TYPE, CPP_TYPE, NAME)                                  \
  _APPLY_FOR_ALL_COLUMN_TYPES((VALUE_TYPE),                                                                \
    using _SOA_CAT(ConstColumn, NAME) = ConstColumn<CPP_TYPE, _SOA_CAT(Metadata::ColumnTypeOf_, NAME)>;    \
    SOA_HOST_DEVICE SOA_INLINE                                                                             \
    _SOA_CAT(ConstColumn, NAME)::NoParamReturnType NAME() const {                                          \
      return _SOA_CAT(ConstColumn, NAME)(_SOA_CAT(NAME, Parameters_), elements_)();                        \
    }                                                                                                      \
    SOA_HOST_DEVICE SOA_INLINE                                                                             \
    _SOA_CAT(ConstColumn, NAME)::ParamReturnType NAME(                                                     \
      cms::soa::detail::IndexWithSourceLocation<rangeChecking> _soa_impl_index) const {                    \
      if constexpr (rangeChecking != cms::soa::RangeChecking::disabled) {                                  \
        if (_soa_impl_index.value_ >= elements_ or _soa_impl_index.value_ < 0)                             \
          SOA_THROW_OUT_OF_RANGE("Out of range index in mutable " #NAME "(size_type index)",               \
                                 _soa_impl_index, elements_)                                               \
      }                                                                                                    \
      return _SOA_CAT(ConstColumn, NAME)(_SOA_CAT(NAME, Parameters_), elements_)(_soa_impl_index.value_);})
// clang-format on

#define _DECLARE_VIEW_SOA_CONST_ACCESSOR(R, DATA, SPEC) \
  _DECLARE_VIEW_SOA_CONST_ACCESSOR_IMPL(_C_KIND(SPEC), _C_CPP_TYPE(SPEC), _C_NAME(SPEC))

/**
 * Const SoA class member declaration (column pointers and parameters).
 */
#define _DECLARE_CONST_VIEW_SOA_MEMBER(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                   \
    typename _SOA_CAT(Metadata::ParametersTypeOf_, _C_NAME(SPEC))::ConstType _SOA_CAT(_C_NAME(SPEC), Parameters_);)

/**
 * Member type pointers for referencing by name
 */
// clang-format off
#define _DECLARE_VIEW_MEMBER_POINTERS(R, DATA, SPEC)                         \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                          \
    SOA_HOST_DEVICE SOA_INLINE auto* _SOA_CAT(addressOf_, _C_NAME(SPEC))() { \
      return _SOA_CAT(parametersOf_, _C_NAME(SPEC))().addr_;                 \
    };)
// clang-format on

/**
 * Generator of accessors for (const) view Metarecords subclass.
 */
#define _ACCESSORS_STRUCT_MEMBERS(R, DATA, SPEC)                                                                 \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                              \
    std::tuple<typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)), size_type> _C_NAME(SPEC)() const { \
      return std::make_tuple(_SOA_CAT(_C_NAME(SPEC), _), parent_.elements_);                                     \
    })

/**
 * Generator of members for view Metarecords subclass.
 */
#define _DECLARE_STRUCT_DATA_MEMBER(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                \
    typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)) _SOA_CAT(_C_NAME(SPEC), _);)

/**
 * Generator of view member list.
 */
#define _DECLARE_VIEW_MEMBER_LIST(R, DATA, SPEC) _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, (_C_NAME(SPEC)))

/**
 * Generator of parameters for view Metarecords subclass.
 */
#define _DECLARE_VIEW_CONSTRUCTOR_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                      \
    (std::tuple<typename Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)), size_type> _C_NAME(SPEC)))

// clang-format off
#define _INITIALIZE_VIEW_PARAMETERS_AND_SIZE(R, DATA, SPEC)                                                  \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC,                                                                          \
    if (not readyToSet) {                                                                                    \
      base_type::elements_ = std::get<1>(_C_NAME(SPEC));                                                     \
      readyToSet = true;                                                                                     \
    }                                                                                                        \
    if (base_type::elements_ != std::get<1>(_C_NAME(SPEC))) {                                                \
      cms::soa::detail::throwRuntimeError(                                                                   \
                        "In constructor by column pointers: number of elements not equal for every column: " \
                        BOOST_PP_STRINGIZE(_C_NAME(SPEC)));}                                                 \
    if constexpr (alignmentEnforcement == AlignmentEnforcement::enforced){                                   \
      cms::soa::detail::checkAlignment(std::get<0>(_C_NAME(SPEC)).data(), alignment,                         \
                        "In constructor by column: misaligned column: " BOOST_PP_STRINGIZE(_C_NAME(SPEC)));} \
  /* For EIGEN columns we additionally check the stride */                                                   \
  _APPLY_FOR_EIGEN(SPEC,                                                                                     \
    if (cms::soa::alignSize(base_type::elements_ * sizeof(_C_CPP_TYPE(SPEC)::Scalar), alignment)             \
        / sizeof(_C_CPP_TYPE(SPEC)::Scalar) != std::get<0>(_C_NAME(SPEC)).stride_) {                         \
      cms::soa::detail::throwRuntimeError(                                                                   \
                        "In constructor by column pointers: stride not equal between eigen columns: "        \
                        BOOST_PP_STRINGIZE(_C_NAME(SPEC)));})                                                \
    base_type::_SOA_CAT(_C_NAME(SPEC), Parameters_) = std::get<0>(_C_NAME(SPEC)); )
  // clang-format on

#define _DECLARE_CONSTRUCTOR_CONST_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, (Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC))::ConstType _C_NAME(SPEC)))

#define _DECLARE_CONSTRUCTOR_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, (Metadata::_SOA_CAT(ParametersTypeOf_, _C_NAME(SPEC)) _C_NAME(SPEC)))

#define _INITIALIZE_COLUMNS(R, DATA, SPEC) _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, (_C_NAME(SPEC)))

#define _INITIALIZE_CONST_COLUMNS(R, DATA, SPEC) \
  _APPLY_FOR_ALL_COLUMN_TYPES(SPEC, (_SOA_CAT(_C_NAME(SPEC), Parameters_){_C_NAME(SPEC)}))

/**
 * Generator of parameters for (non-const) element subclass (expanded comma separated).
 */
#define _DECLARE_VIEW_ELEMENT_VALUE_ARG(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC,                          \
    (typename _SOA_CAT(Metadata::ParametersTypeOf_, _C_NAME(SPEC)) _C_NAME(SPEC)))

/**
 * Generator of element members initializer.
 */
#define _DECLARE_VIEW_ELEM_MEMBER_INIT(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, (_C_NAME(SPEC)(DATA, _C_NAME(SPEC))))

/**
 * Generator of the member-by-member copy operator of the element subclass.
 */
#define _DECLARE_VIEW_ELEMENT_VALUE_COPY(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, _C_NAME(SPEC)() = _soa_impl_other._C_NAME(SPEC)();)

/**
 * Assign the value of the view from the values in the value_element.
 */
// clang-format off
#define _TRIVIAL_VIEW_ASSIGN_VALUE_ELEMENT(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC, _C_NAME(SPEC)() = _soa_impl_value._C_NAME(SPEC);)
// clang-format on

/**
 * Declaration of the private members of the element subclass
 */
// clang-format off
#define _DECLARE_VIEW_ELEMENT_VALUE_MEMBER(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC,                             \
    SoAValue<_SOA_CAT(Metadata::ColumnTypeOf_, _C_NAME(SPEC)), _C_CPP_TYPE(SPEC)> _C_NAME(SPEC);)
// clang-format on

/**
 * Parameters passed to element subclass constructor in operator[]
 *
 * The use of const_cast (inside cms::soa::non_const_ptr) is safe because the constructor of a View binds only to
 * non-const arguments.
 */
#define _DECLARE_VIEW_ELEMENT_CONSTR_CALL(R, DATA, SPEC) \
  _APPLY_FOR_NON_SCALAR(SPEC,                            \
                        (cms::soa::const_cast_SoAParametersImpl(base_type::_SOA_CAT(_C_NAME(SPEC), Parameters_))))

/**
 * Direct access to column pointer and indexed access
 */
// clang-format off
#define _DECLARE_VIEW_SOA_ACCESSOR_IMPL(VALUE_TYPE, CPP_TYPE, NAME)                                                \
  _APPLY_FOR_ALL_COLUMN_TYPES((VALUE_TYPE),                                                                        \
    using _SOA_CAT(MutableColumn, NAME) = MutableColumn<CPP_TYPE, _SOA_CAT(Metadata::ColumnTypeOf_, NAME)>;        \
    SOA_HOST_DEVICE SOA_INLINE                                                                                     \
    _SOA_CAT(MutableColumn, NAME)::NoParamReturnType NAME() const {                                                \
      return _SOA_CAT(MutableColumn, NAME)(                                                                        \
        cms::soa::const_cast_SoAParametersImpl(base_type:: _SOA_CAT(NAME, Parameters_)), base_type::elements_)();  \
    }                                                                                                              \
    SOA_HOST_DEVICE SOA_INLINE                                                                                     \
    _SOA_CAT(MutableColumn, NAME)::ParamReturnType NAME(                                                           \
      cms::soa::detail::IndexWithSourceLocation<rangeChecking> _soa_impl_index) const {                            \
      if constexpr (rangeChecking != cms::soa::RangeChecking::disabled) {                                          \
        if (_soa_impl_index.value_ >= base_type::elements_ or _soa_impl_index.value_ < 0)                          \
          SOA_THROW_OUT_OF_RANGE("Out of range index in mutable " #NAME "(size_type index)",                       \
                                 _soa_impl_index, base_type::elements_)                                            \
      }                                                                                                            \
      return _SOA_CAT(MutableColumn, NAME)(                                                                        \
        cms::soa::const_cast_SoAParametersImpl(base_type:: _SOA_CAT(NAME, Parameters_)),                           \
                                               base_type::elements_)(_soa_impl_index.value_);})
// clang-format on

#define _DECLARE_VIEW_SOA_ACCESSOR(R, DATA, SPEC) \
  _DECLARE_VIEW_SOA_ACCESSOR_IMPL(_C_KIND(SPEC), _C_CPP_TYPE(SPEC), _C_NAME(SPEC))

/*
 * A macro defining a SoA layout (collection of scalars and columns of equal lengths)
 */
// clang-format off
#define GENERATE_SOA_LAYOUT(CLASS, ...)                                                                                \
  template <CMS_SOA_BYTE_SIZE_TYPE ALIGNMENT = cms::soa::CacheLineSize::defaultSize,                                   \
            bool ALIGNMENT_ENFORCEMENT = cms::soa::AlignmentEnforcement::relaxed>                                      \
  struct CLASS {                                                                                                       \
    /* these could be moved to an external type trait to free up the symbol names */                                   \
    using self_type = CLASS;                                                                                           \
    using AlignmentEnforcement = cms::soa::AlignmentEnforcement;                                                       \
                                                                                                                       \
    /* For CUDA applications, we align to the 128 bytes of the cache lines.                                            \
     * See https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#global-memory-3-0 this is still valid      \
     * up to compute capability 8.X.                                                                                   \
     */                                                                                                                \
    using size_type = cms::soa::size_type;                                                                             \
    using byte_size_type = cms::soa::byte_size_type;                                                                   \
    constexpr static byte_size_type defaultAlignment = 128;                                                            \
    constexpr static byte_size_type alignment = ALIGNMENT;                                                             \
    constexpr static bool alignmentEnforcement = ALIGNMENT_ENFORCEMENT;                                                \
    constexpr static byte_size_type conditionalAlignment =                                                             \
        alignmentEnforcement == cms::soa::AlignmentEnforcement::enforced ? alignment : 0;                              \
    /* Those typedefs avoid having commas in macros (which is problematic) */                                          \
    template <cms::soa::SoAColumnType COLUMN_TYPE, class C>                                                            \
    using SoAValueWithConf = cms::soa::SoAValue<COLUMN_TYPE, C, conditionalAlignment>;                                 \
                                                                                                                       \
    template <cms::soa::SoAColumnType COLUMN_TYPE, class C>                                                            \
    using SoAConstValueWithConf = cms::soa::SoAConstValue<COLUMN_TYPE, C, conditionalAlignment>;                       \
                                                                                                                       \
    template <CMS_SOA_BYTE_SIZE_TYPE VIEW_ALIGNMENT = cms::soa::CacheLineSize::defaultSize,                            \
            bool VIEW_ALIGNMENT_ENFORCEMENT = cms::soa::AlignmentEnforcement::relaxed,                                 \
            bool RESTRICT_QUALIFY = cms::soa::RestrictQualify::Default,                                                \
            cms::soa::RangeChecking::Mode RANGE_CHECKING = cms::soa::RangeChecking::Default>                           \
    struct ViewTemplateFreeParams;                                                                                     \
                                                                                                                       \
    /* dump the SoA internal structure */                                                                              \
    SOA_HOST_ONLY                                                                                                      \
    void soaToStreamInternal(std::ostream & _soa_impl_os) const {                                                      \
      _soa_impl_os << #CLASS "(" << elements_ << " elements, byte alignement= " << alignment << ", @"<< mem_ <<"): "   \
         << std::endl;                                                                                                 \
      _soa_impl_os << "  sizeof(" #CLASS "): " << sizeof(CLASS) << std::endl;                                          \
      byte_size_type _soa_impl_offset = 0;                                                                             \
      _SOA_FOR_EACH(_DECLARE_SOA_STREAM_INFO, ~, __VA_ARGS__)                                                          \
      _soa_impl_os << "Final offset = " << _soa_impl_offset << " computeDataSize(...): " << computeDataSize(elements_) \
              << std::endl;                                                                                            \
      _soa_impl_os << std::endl;                                                                                       \
    }                                                                                                                  \
                                                                                                                       \
    /* Helper function used by caller to externally allocate the storage */                                            \
    static constexpr byte_size_type computeDataSize(size_type elements) {                                              \
      byte_size_type _soa_impl_ret = 0;                                                                                \
      _ITERATE_ON_ALL(_ACCUMULATE_SOA_ELEMENT, ~, __VA_ARGS__)                                                         \
      return _soa_impl_ret;                                                                                            \
    }                                                                                                                  \
                                                                                                                       \
    /**                                                                                                                \
     * Helper/friend class allowing SoA introspection.                                                                 \
     */                                                                                                                \
    struct Metadata {                                                                                                  \
      friend CLASS;                                                                                                    \
      SOA_HOST_DEVICE SOA_INLINE size_type size() const { return parent_.elements_; }                                  \
      SOA_HOST_DEVICE SOA_INLINE byte_size_type byteSize() const { return parent_.byteSize_; }                         \
      SOA_HOST_DEVICE SOA_INLINE byte_size_type alignment() const { return CLASS::alignment; }                         \
      SOA_HOST_DEVICE SOA_INLINE std::byte* data() { return parent_.mem_; }                                            \
      SOA_HOST_DEVICE SOA_INLINE const std::byte* data() const { return parent_.mem_; }                                \
      SOA_HOST_DEVICE SOA_INLINE std::byte* nextByte() const { return parent_.mem_ + parent_.byteSize_; }              \
      SOA_HOST_DEVICE SOA_INLINE CLASS cloneToNewAddress(std::byte* _soa_impl_addr) const {                            \
        return CLASS(_soa_impl_addr, parent_.elements_);                                                               \
      }                                                                                                                \
                                                                                                                       \
      _ITERATE_ON_ALL(_DEFINE_METADATA_MEMBERS, ~, __VA_ARGS__)                                                        \
                                                                                                                       \
      struct value_element {                                                                                           \
        SOA_HOST_DEVICE SOA_INLINE value_element                                                                       \
          BOOST_PP_IF(                                                                                                 \
            BOOST_PP_SEQ_SIZE(_ITERATE_ON_ALL(_VALUE_ELEMENT_CTOR_ARGS, ~, __VA_ARGS__) ),                             \
            (_ITERATE_ON_ALL_COMMA(_VALUE_ELEMENT_CTOR_ARGS, ~, __VA_ARGS__)):,                                        \
            ())                                                                                                        \
          BOOST_PP_TUPLE_ENUM(BOOST_PP_IF(                                                                             \
            BOOST_PP_SEQ_SIZE(_ITERATE_ON_ALL(_VALUE_ELEMENT_CTOR_ARGS, ~, __VA_ARGS__)),                              \
            BOOST_PP_SEQ_TO_TUPLE(_ITERATE_ON_ALL(_VALUE_ELEMENT_INITIALIZERS, ~, __VA_ARGS__)),                       \
            ()                                                                                                         \
          )                                                                                                            \
        )                                                                                                              \
        {}                                                                                                             \
                                                                                                                       \
        _ITERATE_ON_ALL(_DEFINE_VALUE_ELEMENT_MEMBERS, ~, __VA_ARGS__)                                                 \
      };                                                                                                               \
                                                                                                                       \
      Metadata& operator=(const Metadata&) = delete;                                                                   \
      Metadata(const Metadata&) = delete;                                                                              \
                                                                                                                       \
    private:                                                                                                           \
      SOA_HOST_DEVICE SOA_INLINE Metadata(const CLASS& _soa_impl_parent) : parent_(_soa_impl_parent) {}                \
      const CLASS& parent_;                                                                                            \
      using ParentClass = CLASS;                                                                                       \
    };                                                                                                                 \
                                                                                                                       \
    friend Metadata;                                                                                                   \
                                                                                                                       \
    SOA_HOST_DEVICE SOA_INLINE const Metadata metadata() const { return Metadata(*this); }                             \
    SOA_HOST_DEVICE SOA_INLINE Metadata metadata() { return Metadata(*this); }                                         \
                                                                                                                       \
    template <CMS_SOA_BYTE_SIZE_TYPE VIEW_ALIGNMENT,                                                                   \
              bool VIEW_ALIGNMENT_ENFORCEMENT,                                                                         \
              bool RESTRICT_QUALIFY,                                                                                   \
              cms::soa::RangeChecking::Mode RANGE_CHECKING>                                                            \
    struct ConstViewTemplateFreeParams {                                                                               \
      /* these could be moved to an external type trait to free up the symbol names */                                 \
      using _SOA_CAT(CLASS, _parametrized) = CLASS<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT>;                        \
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
      /* For CUDA applications, we align to the 128 bytes of the cache lines.                                          \
        * See https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#global-memory-3-0 this is still valid   \
        * up to compute capability 8.X.                                                                                \
        */                                                                                                             \
      constexpr static byte_size_type defaultAlignment = cms::soa::CacheLineSize::defaultSize;                         \
      constexpr static byte_size_type alignment = VIEW_ALIGNMENT;                                                      \
      constexpr static bool alignmentEnforcement = VIEW_ALIGNMENT_ENFORCEMENT;                                         \
      constexpr static byte_size_type conditionalAlignment =                                                           \
          alignmentEnforcement == AlignmentEnforcement::enforced ? alignment : 0;                                      \
      constexpr static bool restrictQualify = RESTRICT_QUALIFY;                                                        \
      constexpr static cms::soa::RangeChecking::Mode rangeChecking = RANGE_CHECKING;                                   \
      template <typename T, cms::soa::SoAColumnType columnType>                                                        \
      using ConstColumn = cms::soa::SoAColumnAccessorsImpl<T, columnType, cms::soa::SoAAccessType::constAccess,        \
                                                           conditionalAlignment, restrictQualify>;                     \
                                                                                                                       \
      /**                                                                                                              \
       * Helper/friend class allowing SoA introspection.                                                               \
       */                                                                                                              \
      struct Metadata {                                                                                                \
        friend ConstViewTemplateFreeParams;                                                                            \
        SOA_HOST_DEVICE SOA_INLINE size_type size() const { return parent_.elements_; }                                \
        /* Alias layout to name-derived identifyer to allow simpler definitions */                                     \
        using TypeOf_Layout = _SOA_CAT(CLASS, _parametrized);                                                          \
                                                                                                                       \
        /* Alias member types to name-derived identifyer to allow simpler definitions */                               \
        _ITERATE_ON_ALL(_DECLARE_VIEW_MEMBER_TYPE_ALIAS, BOOST_PP_EMPTY(), __VA_ARGS__)                                \
        _ITERATE_ON_ALL(_DECLARE_VIEW_MEMBER_CONST_POINTERS, ~, __VA_ARGS__)                                           \
                                                                                                                       \
        /* Forbid copying to avoid const correctness evasion */                                                        \
        Metadata& operator=(const Metadata&) = delete;                                                                 \
        Metadata(const Metadata&) = delete;                                                                            \
                                                                                                                       \
      private:                                                                                                         \
        SOA_HOST_DEVICE SOA_INLINE Metadata(const ConstViewTemplateFreeParams& _soa_impl_parent)                       \
        : parent_(_soa_impl_parent) {}                                                                                 \
        const ConstViewTemplateFreeParams& parent_;                                                                    \
      };                                                                                                               \
                                                                                                                       \
      /**                                                                                                              \
      * Helper/friend class allowing access to size from columns.                                                      \
      */                                                                                                               \
      struct Metarecords {                                                                                             \
        friend ConstViewTemplateFreeParams;                                                                            \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        Metarecords(const ConstViewTemplateFreeParams& _soa_impl_parent) :                                             \
                    parent_(_soa_impl_parent), _ITERATE_ON_ALL_COMMA(_STRUCT_ELEMENT_INITIALIZERS, ~, __VA_ARGS__) {}  \
        _ITERATE_ON_ALL(_CONST_ACCESSORS_STRUCT_MEMBERS, ~, __VA_ARGS__)                                               \
        private:                                                                                                       \
          const ConstViewTemplateFreeParams& parent_;                                                                  \
          _ITERATE_ON_ALL(_DECLARE_STRUCT_CONST_DATA_MEMBER, ~, __VA_ARGS__)                                           \
      };                                                                                                               \
      SOA_HOST_DEVICE SOA_INLINE const Metadata metadata() const { return Metadata(*this); }                           \
      SOA_HOST_DEVICE SOA_INLINE const Metarecords records() const { return Metarecords(*this); }                      \
                                                                                                                       \
      /* Trivial constuctor */                                                                                         \
      ConstViewTemplateFreeParams() = default;                                                                         \
                                                                                                                       \
      /* Constructor relying the layout */                                                                             \
      SOA_HOST_ONLY ConstViewTemplateFreeParams(const Metadata::TypeOf_Layout& layout)                                 \
      : elements_(layout.metadata().size()),                                                                           \
        _ITERATE_ON_ALL_COMMA(_DECLARE_VIEW_MEMBER_INITIALIZERS, ~, __VA_ARGS__) {}                                    \
                                                                                                                       \
      /* Constructor relying on individually provided column structs */                                                \
      SOA_HOST_ONLY ConstViewTemplateFreeParams(_ITERATE_ON_ALL_COMMA(                                                 \
                _DECLARE_CONST_VIEW_CONSTRUCTOR_COLUMNS, ~, __VA_ARGS__)) {                                            \
        bool readyToSet = false;                                                                                       \
        _ITERATE_ON_ALL(_INITIALIZE_CONST_VIEW_PARAMETERS_AND_SIZE, ~, __VA_ARGS__)                                    \
      }                                                                                                                \
                                                                                                                       \
      /* Copiable */                                                                                                   \
      ConstViewTemplateFreeParams(ConstViewTemplateFreeParams const&) = default;                                       \
      ConstViewTemplateFreeParams& operator=(ConstViewTemplateFreeParams const&) = default;                            \
                                                                                                                       \
      /* Copy constructor for other parameters */                                                                      \
      template <CMS_SOA_BYTE_SIZE_TYPE OTHER_VIEW_ALIGNMENT,                                                           \
                bool OTHER_VIEW_ALIGNMENT_ENFORCEMENT,                                                                 \
                bool OTHER_RESTRICT_QUALIFY,                                                                           \
                cms::soa::RangeChecking::Mode OTHER_RANGE_CHECKING>                                                    \
      ConstViewTemplateFreeParams(ConstViewTemplateFreeParams<OTHER_VIEW_ALIGNMENT,                                    \
        OTHER_VIEW_ALIGNMENT_ENFORCEMENT, OTHER_RESTRICT_QUALIFY, OTHER_RANGE_CHECKING> const& other)                  \
        : ConstViewTemplateFreeParams{other.elements_,                                                                 \
            _ITERATE_ON_ALL_COMMA(_DECLARE_VIEW_OTHER_MEMBER_LIST, BOOST_PP_EMPTY(), __VA_ARGS__)                      \
          } {}                                                                                                         \
                                                                                                                       \
      SOA_HOST_DEVICE                                                                                                  \
      ConstViewTemplateFreeParams(size_type elems,                                                                     \
        _ITERATE_ON_ALL_COMMA(_DECLARE_CONSTRUCTOR_CONST_COLUMNS, ~, __VA_ARGS__)) :                                   \
        elements_{elems}, _ITERATE_ON_ALL_COMMA(_INITIALIZE_CONST_COLUMNS, ~, __VA_ARGS__) { }                         \
                                                                                                                       \
      /* Copy operator for other parameters */                                                                         \
      template <CMS_SOA_BYTE_SIZE_TYPE OTHER_VIEW_ALIGNMENT,                                                           \
          bool OTHER_VIEW_ALIGNMENT_ENFORCEMENT,                                                                       \
          bool OTHER_RESTRICT_QUALIFY,                                                                                 \
          cms::soa::RangeChecking::Mode OTHER_RANGE_CHECKING>                                                          \
      ConstViewTemplateFreeParams& operator=(ConstViewTemplateFreeParams<OTHER_VIEW_ALIGNMENT,                         \
          OTHER_VIEW_ALIGNMENT_ENFORCEMENT, OTHER_RESTRICT_QUALIFY, OTHER_RANGE_CHECKING> const& other)                \
          { return *this = ConstViewTemplateFreeParams(other); }                                                       \
                                                                                                                       \
      /* Movable */                                                                                                    \
      ConstViewTemplateFreeParams(ConstViewTemplateFreeParams &&) = default;                                           \
      ConstViewTemplateFreeParams& operator=(ConstViewTemplateFreeParams &&) = default;                                \
                                                                                                                       \
      /* Trivial destuctor */                                                                                          \
      ~ConstViewTemplateFreeParams() = default;                                                                        \
                                                                                                                       \
      /* AoS-like accessor (const) */                                                                                  \
      struct const_element {                                                                                           \
        using const_view_type = ConstViewTemplateFreeParams;                                                           \
        template <cms::soa::SoAColumnType COLUMN_TYPE, typename T>                                                     \
        using SoAConstValue = cms::soa::SoAConstValue<COLUMN_TYPE, T, conditionalAlignment, restrictQualify>;          \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        const_element(size_type                                                                                        \
           _APPEND_TOKEN(_ITERATE_ON_ALL(_DECLARE_CONST_VIEW_ELEMENT_VALUE_ARG, ~, __VA_ARGS__), _soa_impl_index)      \
           _APPEND_COMMA(_ITERATE_ON_ALL(_DECLARE_CONST_VIEW_ELEMENT_VALUE_ARG, ~, __VA_ARGS__)))                      \
           _APPEND_LIST_INIT(_ITERATE_ON_ALL(_DECLARE_VIEW_CONST_ELEM_MEMBER_INIT, _soa_impl_index, __VA_ARGS__)) {}   \
        _ITERATE_ON_ALL(_DECLARE_VIEW_CONST_ELEMENT_ACCESSOR, ~, __VA_ARGS__)                                          \
                                                                                                                       \
        ENUM_IF_VALID(_ITERATE_ON_ALL(GENERATE_CONST_METHODS, ~, __VA_ARGS__))                                         \
                                                                                                                       \
        private:                                                                                                       \
        _ITERATE_ON_ALL(_DECLARE_VIEW_CONST_ELEMENT_VALUE_MEMBER, ~, __VA_ARGS__)                                      \
      };                                                                                                               \
                                                                                                                       \
      SOA_HOST_DEVICE SOA_INLINE                                                                                       \
      const const_element operator[](cms::soa::detail::IndexWithSourceLocation<rangeChecking> _soa_impl_index) const { \
        if constexpr (rangeChecking != cms::soa::RangeChecking::disabled) {                                            \
          if (_soa_impl_index.value_ >= elements_ or _soa_impl_index.value_ < 0)                                       \
            SOA_THROW_OUT_OF_RANGE("Out of range index in ConstViewTemplateFreeParams " #CLASS "::operator[]",         \
              _soa_impl_index, elements_)                                                                              \
        }                                                                                                              \
        return const_element{_soa_impl_index.value_                                                                    \
            _APPEND_COMMA(_ITERATE_ON_ALL(_DECLARE_VIEW_CONST_ELEMENT_CONSTR_CALL, ~, __VA_ARGS__))                    \
        };                                                                                                             \
      }                                                                                                                \
                                                                                                                       \
      /* const accessors */                                                                                            \
      _ITERATE_ON_ALL(_DECLARE_VIEW_SOA_CONST_ACCESSOR, ~, __VA_ARGS__)                                                \
      ENUM_IF_VALID(_ITERATE_ON_ALL(GENERATE_CONST_VIEW_METHODS, ~, __VA_ARGS__))                                      \
                                                                                                                       \
      /* dump the SoA internal structure */                                                                            \
      template <typename T>                                                                                            \
      SOA_HOST_ONLY friend void dump();                                                                                \
                                                                                                                       \
      private:                                                                                                         \
        size_type elements_ = 0;                                                                                       \
        _ITERATE_ON_ALL(_DECLARE_CONST_VIEW_SOA_MEMBER, ~, __VA_ARGS__)                                                \
      };                                                                                                               \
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
      /* these could be moved to an external type trait to free up the symbol names */                                 \
      using base_type = ConstViewTemplateFreeParams<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT,                        \
                                                    RESTRICT_QUALIFY, RANGE_CHECKING>;                                 \
      using _SOA_CAT(CLASS, _parametrized) = CLASS<VIEW_ALIGNMENT, VIEW_ALIGNMENT_ENFORCEMENT>;                        \
      using size_type = cms::soa::size_type;                                                                           \
      using byte_size_type = cms::soa::byte_size_type;                                                                 \
      using AlignmentEnforcement = cms::soa::AlignmentEnforcement;                                                     \
                                                                                                                       \
      /* For CUDA applications, we align to the 128 bytes of the cache lines.                                          \
       * See https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#global-memory-3-0 this is still valid    \
       * up to compute capability 8.X.                                                                                 \
       */                                                                                                              \
      constexpr static byte_size_type defaultAlignment = cms::soa::CacheLineSize::defaultSize;                         \
      constexpr static byte_size_type alignment = VIEW_ALIGNMENT;                                                      \
      constexpr static bool alignmentEnforcement = VIEW_ALIGNMENT_ENFORCEMENT;                                         \
      constexpr static byte_size_type conditionalAlignment =                                                           \
          alignmentEnforcement == AlignmentEnforcement::enforced ? alignment : 0;                                      \
      constexpr static bool restrictQualify = RESTRICT_QUALIFY;                                                        \
      constexpr static cms::soa::RangeChecking::Mode rangeChecking = RANGE_CHECKING;                                   \
      template <typename T, cms::soa::SoAColumnType columnType>                                                        \
      using MutableColumn = cms::soa::SoAColumnAccessorsImpl<T, columnType, cms::soa::SoAAccessType::mutableAccess,    \
                                                             conditionalAlignment, restrictQualify>;                   \
                                                                                                                       \
      /**                                                                                                              \
       * Helper/friend class allowing SoA introspection.                                                               \
       */                                                                                                              \
      struct Metadata {                                                                                                \
        friend ViewTemplateFreeParams;                                                                                 \
        SOA_HOST_DEVICE SOA_INLINE size_type size() const { return parent_.elements_; }                                \
        /* Alias layout to name-derived identifyer to allow simpler definitions */                                     \
        using TypeOf_Layout = _SOA_CAT(CLASS, _parametrized);                                                          \
                                                                                                                       \
        /* Alias member types to name-derived identifyer to allow simpler definitions */                               \
        _ITERATE_ON_ALL(_DECLARE_VIEW_MEMBER_TYPE_ALIAS, cms::soa::const_cast_SoAParametersImpl, __VA_ARGS__)          \
        _ITERATE_ON_ALL(_DECLARE_VIEW_MEMBER_POINTERS, ~, __VA_ARGS__)                                                 \
        _ITERATE_ON_ALL(_DECLARE_VIEW_MEMBER_CONST_POINTERS, ~, __VA_ARGS__)                                           \
                                                                                                                       \
        /* Forbid copying to avoid const correctness evasion */                                                        \
        Metadata& operator=(const Metadata&) = delete;                                                                 \
        Metadata(const Metadata&) = delete;                                                                            \
                                                                                                                       \
      private:                                                                                                         \
        SOA_HOST_DEVICE SOA_INLINE Metadata(const ViewTemplateFreeParams& _soa_impl_parent)                            \
        : parent_(_soa_impl_parent) {}                                                                                 \
        const ViewTemplateFreeParams& parent_;                                                                         \
      };                                                                                                               \
                                                                                                                       \
      /**                                                                                                              \
       * Helper/friend class allowing access to size from columns.                                                     \
       */                                                                                                              \
      struct Metarecords {                                                                                             \
        friend ViewTemplateFreeParams;                                                                                 \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        Metarecords(const ViewTemplateFreeParams& _soa_impl_parent) :                                                  \
                    parent_(_soa_impl_parent), _ITERATE_ON_ALL_COMMA(_STRUCT_ELEMENT_INITIALIZERS, ~, __VA_ARGS__) {}  \
        _ITERATE_ON_ALL(_ACCESSORS_STRUCT_MEMBERS, ~, __VA_ARGS__)                                                     \
        private:                                                                                                       \
          const ViewTemplateFreeParams& parent_;                                                                       \
          _ITERATE_ON_ALL(_DECLARE_STRUCT_DATA_MEMBER, ~, __VA_ARGS__)                                                 \
      };                                                                                                               \
                                                                                                                       \
      SOA_HOST_DEVICE SOA_INLINE const Metadata metadata() const { return Metadata(*this); }                           \
      SOA_HOST_DEVICE SOA_INLINE Metadata metadata() { return Metadata(*this); }                                       \
      SOA_HOST_DEVICE SOA_INLINE const Metarecords records() const { return Metarecords(*this); }                      \
      SOA_HOST_DEVICE SOA_INLINE Metarecords records() { return Metarecords(*this); }                                  \
                                                                                                                       \
      /* Trivial constuctor */                                                                                         \
      ViewTemplateFreeParams() = default;                                                                              \
                                                                                                                       \
      /* Constructor relying on user provided layout */                                                                \
      SOA_HOST_ONLY ViewTemplateFreeParams(const Metadata::TypeOf_Layout& layout)                                      \
        : base_type{layout} {}                                                                                         \
                                                                                                                       \
      /* Constructor relying on individually provided column structs */                                                \
      SOA_HOST_ONLY ViewTemplateFreeParams(                                                                            \
                    _ITERATE_ON_ALL_COMMA(_DECLARE_VIEW_CONSTRUCTOR_COLUMNS, ~, __VA_ARGS__)) {                        \
        bool readyToSet = false;                                                                                       \
        _ITERATE_ON_ALL(_INITIALIZE_VIEW_PARAMETERS_AND_SIZE, ~, __VA_ARGS__)                                          \
      }                                                                                                                \
                                                                                                                       \
      SOA_HOST_DEVICE ViewTemplateFreeParams(size_type elems,                                                          \
        _ITERATE_ON_ALL_COMMA(_DECLARE_CONSTRUCTOR_COLUMNS, ~, __VA_ARGS__)) :                                         \
        base_type{elems, _ITERATE_ON_ALL_COMMA(_INITIALIZE_COLUMNS, ~, __VA_ARGS__)} { }                               \
      /* Copiable */                                                                                                   \
      ViewTemplateFreeParams(ViewTemplateFreeParams const&) = default;                                                 \
      ViewTemplateFreeParams& operator=(ViewTemplateFreeParams const&) = default;                                      \
                                                                                                                       \
      /* Copy constructor for other parameters */                                                                      \
      template <CMS_SOA_BYTE_SIZE_TYPE OTHER_VIEW_ALIGNMENT,                                                           \
                bool OTHER_VIEW_ALIGNMENT_ENFORCEMENT,                                                                 \
                bool OTHER_RESTRICT_QUALIFY,                                                                           \
                cms::soa::RangeChecking::Mode OTHER_RANGE_CHECKING>                                                    \
      ViewTemplateFreeParams(ViewTemplateFreeParams<OTHER_VIEW_ALIGNMENT, OTHER_VIEW_ALIGNMENT_ENFORCEMENT,            \
                                                    OTHER_RESTRICT_QUALIFY, OTHER_RANGE_CHECKING> const& other)        \
      : base_type{other.elements_,                                                                                     \
                  _ITERATE_ON_ALL_COMMA(_DECLARE_VIEW_OTHER_MEMBER_LIST, BOOST_PP_EMPTY(), __VA_ARGS__)                \
                } {}                                                                                                   \
      /* Copy operator for other parameters */                                                                         \
      template <CMS_SOA_BYTE_SIZE_TYPE OTHER_VIEW_ALIGNMENT,                                                           \
                bool OTHER_VIEW_ALIGNMENT_ENFORCEMENT,                                                                 \
                bool OTHER_RESTRICT_QUALIFY,                                                                           \
                cms::soa::RangeChecking::Mode OTHER_RANGE_CHECKING>                                                    \
      ViewTemplateFreeParams& operator=(ViewTemplateFreeParams<OTHER_VIEW_ALIGNMENT,                                   \
        OTHER_VIEW_ALIGNMENT_ENFORCEMENT, OTHER_RESTRICT_QUALIFY, OTHER_RANGE_CHECKING> const& other) {                \
        static_cast<base_type&>(*this) = static_cast<base_type const&>(other);                                         \
        return *this;                                                                                                  \
        }                                                                                                              \
                                                                                                                       \
      /* Movable */                                                                                                    \
      ViewTemplateFreeParams(ViewTemplateFreeParams &&) = default;                                                     \
      ViewTemplateFreeParams& operator=(ViewTemplateFreeParams &&) = default;                                          \
                                                                                                                       \
      /* Trivial destuctor */                                                                                          \
      ~ViewTemplateFreeParams() = default;                                                                             \
                                                                                                                       \
      /* AoS-like accessor (const) */                                                                                  \
      using const_element = typename base_type::const_element;                                                         \
      /* inherit const accessors from ConstView */                                                                     \
      using base_type::operator[];                                                                                     \
                                                                                                                       \
      /* AoS-like accessor (mutable) */                                                                                \
      struct element {                                                                                                 \
        using const_view_type = typename ViewTemplateFreeParams::base_type;                                            \
        using value_element = typename _SOA_CAT(CLASS, _parametrized)::Metadata::value_element;                        \
        template <cms::soa::SoAColumnType COLUMN_TYPE, typename T>                                                     \
        using SoAValue = cms::soa::SoAValue<COLUMN_TYPE, T, conditionalAlignment, restrictQualify>;                    \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        element(size_type                                                                                              \
                _APPEND_TOKEN(_ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_ARG, ~, __VA_ARGS__), _soa_impl_index)       \
                _APPEND_COMMA(_ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_ARG, ~, __VA_ARGS__)))                       \
                _APPEND_LIST_INIT(_ITERATE_ON_ALL(_DECLARE_VIEW_ELEM_MEMBER_INIT, _soa_impl_index, __VA_ARGS__)) {}    \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        element& operator=(const element& _soa_impl_other) {                                                           \
          _ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_COPY, ~, __VA_ARGS__)                                            \
          return *this;                                                                                                \
        }                                                                                                              \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        element& operator=(const const_element& _soa_impl_other) {                                                     \
          _ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_COPY, ~, __VA_ARGS__)                                            \
          return *this;                                                                                                \
        }                                                                                                              \
        /* Assignment operator element and const_element coming from a view with different templates */                \
        template <typename OTHER_ELEMENT>                                                                              \
          requires std::is_convertible_v<typename OTHER_ELEMENT::const_view_type, const_view_type>                     \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        element& operator=(const OTHER_ELEMENT& _soa_impl_other) {                                                     \
          _ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_COPY, ~, __VA_ARGS__)                                            \
          return *this;                                                                                                \
        }                                                                                                              \
        /* Extra operator=() for mutable element to emulate the aggregate initialisation syntax */                     \
        SOA_HOST_DEVICE SOA_INLINE                                                                                     \
        element& operator=(const value_element& _soa_impl_value) {                                                     \
          _ITERATE_ON_ALL(_TRIVIAL_VIEW_ASSIGN_VALUE_ELEMENT, ~, __VA_ARGS__)                                          \
          return *this;                                                                                                \
        }                                                                                                              \
                                                                                                                       \
        ENUM_IF_VALID(_ITERATE_ON_ALL(GENERATE_METHODS, ~, __VA_ARGS__))                                               \
        ENUM_IF_VALID(_ITERATE_ON_ALL(GENERATE_CONST_METHODS, ~, __VA_ARGS__))                                         \
                                                                                                                       \
        _ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_VALUE_MEMBER, ~, __VA_ARGS__)                                            \
      };                                                                                                               \
                                                                                                                       \
      SOA_HOST_DEVICE SOA_INLINE                                                                                       \
      element operator[](cms::soa::detail::IndexWithSourceLocation<rangeChecking> _soa_impl_index) {                   \
        if constexpr (rangeChecking != cms::soa::RangeChecking::disabled) {                                            \
          if (_soa_impl_index.value_ >= base_type::elements_ or _soa_impl_index.value_ < 0)                            \
            SOA_THROW_OUT_OF_RANGE("Out of range index in ViewTemplateFreeParams" #CLASS "::operator[]",               \
              _soa_impl_index, base_type::elements_)                                                                   \
        }                                                                                                              \
        return element{                                                                                                \
          _soa_impl_index.value_ _APPEND_COMMA(_ITERATE_ON_ALL(_DECLARE_VIEW_ELEMENT_CONSTR_CALL, ~, __VA_ARGS__))     \
        };                                                                                                             \
      }                                                                                                                \
                                                                                                                       \
      /* non-const accessors */                                                                                        \
      _ITERATE_ON_ALL(_DECLARE_VIEW_SOA_ACCESSOR, ~, __VA_ARGS__)                                                      \
      ENUM_IF_VALID(_ITERATE_ON_ALL(GENERATE_VIEW_METHODS, ~, __VA_ARGS__))                                            \
                                                                                                                       \
      /* dump the SoA internal structure */                                                                            \
      template <typename T>                                                                                            \
      SOA_HOST_ONLY friend void dump();                                                                                \
    };                                                                                                                 \
                                                                                                                       \
    template <bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    using ViewTemplate = ViewTemplateFreeParams<ALIGNMENT, ALIGNMENT_ENFORCEMENT, RESTRICT_QUALIFY, RANGE_CHECKING>;   \
                                                                                                                       \
    using View = ViewTemplate<cms::soa::RestrictQualify::Default, cms::soa::RangeChecking::Default>;                   \
                                                                                                                       \
    /* Helper struct to loop over the columns without using name for non-mutable data */                               \
    struct ConstDescriptor {                                                                                           \
      ConstDescriptor() = default;                                                                                     \
                                                                                                                       \
      explicit ConstDescriptor(ConstView const view)                                                                   \
          : buff{ _ITERATE_ON_ALL_COMMA(_ASSIGN_SPAN_TO_COLUMNS, ~, __VA_ARGS__)},                                     \
            parameterTypes{ _ITERATE_ON_ALL_COMMA(_ASSIGN_PARAMETER_TO_COLUMNS, ~, __VA_ARGS__)} {}                    \
                                                                                                                       \
      std::tuple<_ITERATE_ON_ALL_COMMA(_DECLARE_CONST_DESCRIPTOR_SPANS, ~, __VA_ARGS__)> buff;                         \
      std::tuple<_ITERATE_ON_ALL_COMMA(_DECLARE_CONST_DESCRIPTOR_PARAMETER_TYPES, ~, __VA_ARGS__)> parameterTypes;     \
      static constexpr size_type num_cols = std::tuple_size<std::tuple<                                                \
                                    _ITERATE_ON_ALL_COMMA(_DECLARE_CONST_DESCRIPTOR_SPANS, ~, __VA_ARGS__)>>::value;   \
      static constexpr std::array<cms::soa::SoAColumnType, num_cols> columnTypes = {{                                  \
        _ITERATE_ON_ALL_COMMA(_DECLARE_COLUMN_TYPE, ~, __VA_ARGS__)}};                                                 \
      static constexpr std::array<std::string_view, num_cols> names = {{                                               \
        _ITERATE_ON_ALL_COMMA(_DECLARE_COLUMN_NAME, ~, __VA_ARGS__)}};                                                 \
    };                                                                                                                 \
                                                                                                                       \
    /* Helper struct to loop over the columns without using name for mutable data */                                   \
    struct Descriptor {                                                                                                \
      Descriptor() = default;                                                                                          \
                                                                                                                       \
      explicit Descriptor(View view)                                                                                   \
          : buff{ _ITERATE_ON_ALL_COMMA(_ASSIGN_SPAN_TO_COLUMNS, ~, __VA_ARGS__)},                                     \
            parameterTypes{ _ITERATE_ON_ALL_COMMA(_ASSIGN_PARAMETER_TO_COLUMNS, ~, __VA_ARGS__)} {}                    \
                                                                                                                       \
      std::tuple<_ITERATE_ON_ALL_COMMA(_DECLARE_DESCRIPTOR_SPANS, ~, __VA_ARGS__)> buff;                               \
      std::tuple<_ITERATE_ON_ALL_COMMA(_DECLARE_DESCRIPTOR_PARAMETER_TYPES, ~, __VA_ARGS__)> parameterTypes;           \
      static constexpr size_type num_cols = std::tuple_size<std::tuple<                                                \
                                    _ITERATE_ON_ALL_COMMA(_DECLARE_DESCRIPTOR_SPANS, ~, __VA_ARGS__)>>::value;         \
      static constexpr std::array<cms::soa::SoAColumnType, num_cols> columnTypes = {{                                  \
        _ITERATE_ON_ALL_COMMA(_DECLARE_COLUMN_TYPE, ~, __VA_ARGS__)}};                                                 \
      static constexpr std::array<std::string_view, num_cols> names = {{                                               \
        _ITERATE_ON_ALL_COMMA(_DECLARE_COLUMN_NAME, ~, __VA_ARGS__)}};                                                 \
    };                                                                                                                 \
                                                                                                                       \
    /* Trivial constuctor */                                                                                           \
    CLASS()                                                                                                            \
        : mem_(nullptr),                                                                                               \
          elements_(0),                                                                                                \
          byteSize_(0),                                                                                                \
          _ITERATE_ON_ALL_COMMA(_DECLARE_MEMBER_TRIVIAL_CONSTRUCTION, ~, __VA_ARGS__) {}                               \
                                                                                                                       \
    /* Constructor relying on user provided storage (implementation shared with ROOT streamer) */                      \
    SOA_HOST_ONLY CLASS(std::byte* mem, size_type elements) : mem_(mem), elements_(elements), byteSize_(0) {           \
      organizeColumnsFromBuffer();                                                                                     \
    }                                                                                                                  \
                                                                                                                       \
    /* Explicit copy constructor and assignment operator */                                                            \
    SOA_HOST_ONLY CLASS(CLASS const& _soa_impl_other)                                                                  \
        : mem_(_soa_impl_other.mem_),                                                                                  \
          elements_(_soa_impl_other.elements_),                                                                        \
          byteSize_(_soa_impl_other.byteSize_),                                                                        \
          _ITERATE_ON_ALL_COMMA(_DECLARE_MEMBER_COPY_CONSTRUCTION, ~, __VA_ARGS__) {}                                  \
                                                                                                                       \
    SOA_HOST_ONLY CLASS& operator=(CLASS const& _soa_impl_other) {                                                     \
        mem_ = _soa_impl_other.mem_;                                                                                   \
        elements_ = _soa_impl_other.elements_;                                                                         \
        byteSize_ = _soa_impl_other.byteSize_;                                                                         \
        _ITERATE_ON_ALL(_DECLARE_MEMBER_ASSIGNMENT, ~, __VA_ARGS__)                                                    \
        return *this;                                                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Helper to implement View as derived from ConstView in SoABlocks implementation */                               \
    template <bool RESTRICT_QUALIFY, cms::soa::RangeChecking::Mode RANGE_CHECKING>                                     \
    SOA_HOST_DEVICE SOA_INLINE static ViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING> const_cast_View(                  \
      ConstViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING> const& view)  {                                              \
      return ViewTemplate<RESTRICT_QUALIFY, RANGE_CHECKING>{                                                           \
        view.metadata().size(), _ITERATE_ON_ALL_COMMA(_DECLARE_CONST_CAST_COLUMNS, ~, __VA_ARGS__)};                   \
    }                                                                                                                  \
                                                                                                                       \
    /*                                                                                                                 \
     * Method for copying the data from a generic View to a memory blob.                                               \
     * Host-only data can be handled by this method.                                                                   \
     */                                                                                                                \
    SOA_HOST_ONLY void deepCopy(ConstView const& view) {                                                               \
      if (elements_ < view.metadata().size())                                                                          \
        cms::soa::detail::throwRuntimeError(                                                                           \
            "In "#CLASS"::deepCopy method: number of elements mismatch ");                                             \
      _ITERATE_ON_ALL(_COPY_VIEW_COLUMNS, ~, __VA_ARGS__)                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* ROOT read streamer */                                                                                           \
    template <typename T>                                                                                              \
    void ROOTReadStreamer(T & onfile) {                                                                                \
      _ITERATE_ON_ALL(_STREAMER_READ_SOA_DATA_MEMBER, ~, __VA_ARGS__)                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* ROOT allocation cleanup */                                                                                      \
    void ROOTStreamerCleaner() {                                                                                       \
      /* This function should only be called from the PortableCollection ROOT streamer */                              \
      _ITERATE_ON_ALL(_ROOT_FREE_SOA_COLUMN_OR_SCALAR, ~, __VA_ARGS__)                                                 \
    }                                                                                                                  \
                                                                                                                       \
    /* Dump the SoA internal structure */                                                                              \
    template <typename T>                                                                                              \
    SOA_HOST_ONLY friend void dump();                                                                                  \
                                                                                                                       \
  private:                                                                                                             \
    /* Helper method for the user provided storage constructor and ROOT streamer */                                    \
    void organizeColumnsFromBuffer() {                                                                                 \
      if constexpr (alignmentEnforcement == cms::soa::AlignmentEnforcement::enforced)                                  \
        cms::soa::detail::checkAlignment(mem_, alignment, "In " #CLASS "::" #CLASS ": misaligned buffer");             \
      auto _soa_impl_curMem = mem_;                                                                                    \
      _ITERATE_ON_ALL(_ASSIGN_SOA_COLUMN_OR_SCALAR, ~, __VA_ARGS__)                                                    \
      /* Sanity check: we should have reached the computed size, only on host code */                                  \
      byteSize_ = computeDataSize(elements_);                                                                          \
      if (mem_ + byteSize_ != _soa_impl_curMem)                                                                        \
        cms::soa::detail::throwRuntimeError("In " #CLASS "::" #CLASS ": unexpected end pointer.");                     \
    }                                                                                                                  \
                                                                                                                       \
    /* Helper function to compute the total number of methods */                                                       \
    static constexpr std::pair<size_type, size_type> computeMethodsNumber() {                                          \
      size_type _soa_methods_count = 0;                                                                                \
      size_type _soa_const_methods_count = 0;                                                                          \
                                                                                                                       \
      _ITERATE_ON_ALL(_COUNT_SOA_METHODS, _soa_methods_count, __VA_ARGS__)                                             \
      _ITERATE_ON_ALL(_COUNT_SOA_CONST_METHODS, _soa_const_methods_count, __VA_ARGS__)                                 \
                                                                                                                       \
      return {_soa_methods_count, _soa_const_methods_count};                                                           \
    }                                                                                                                  \
                                                                                                                       \
    /* compile-time error launched if more than one macro for methods is declared */                                   \
    static_assert(computeMethodsNumber().first <= 1,                                                                   \
                  "There can be at most one SOA_ELEMENT_METHODS macro."                                                \
                  "Please declare all your methods inside the same macro.");                                           \
                                                                                                                       \
    static_assert(computeMethodsNumber().second <= 1,                                                                  \
                  "There can be at most one SOA_CONST_ELEMENT_METHODS macro."                                          \
                  "Please declare all your methods inside the same macro.");                                           \
                                                                                                                       \
    /* Data members */                                                                                                 \
    std::byte* mem_ EDM_REFLEX_TRANSIENT;                                                                              \
    size_type elements_;                                                                                               \
    size_type const scalar_ = 1;                                                                                       \
    byte_size_type byteSize_ EDM_REFLEX_TRANSIENT;                                                                     \
    /* TODO: The layout will contain SoAParametersImpl as members for the columns, which will allow the use of         \
    * more template helper functions. */                                                                               \
    _ITERATE_ON_ALL(_DECLARE_SOA_DATA_MEMBER, ~, __VA_ARGS__)                                                          \
    /* Making the code conditional is problematic in macros as the commas will interfere with parameter lisings     */ \
    /* So instead we make the code unconditional with paceholder names which are protected by a private protection. */ \
    /* This will be handled later as we handle the integration of the view as a subclass of the layout.             */ \
  };
// clang-format on

#endif  // DataFormats_SoATemplate_interface_SoALayout_h
