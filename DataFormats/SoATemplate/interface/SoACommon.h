#ifndef DataFormats_SoATemplate_interface_SoACommon_h
#define DataFormats_SoATemplate_interface_SoACommon_h

/*
 * Definitions of SoA common parameters for SoA class generators
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cassert>
#include <cstring>
#include <memory>
#include <ostream>
#include <sstream>
#include <span>
#include <source_location>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#ifdef __HIPCC__
#include <hip/hip_runtime_api.h>
#endif

#include "FWCore/Utilities/interface/concatenate.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "FWCore/Utilities/interface/typedefs.h"

// CUDA/ROCm attributes
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SOA_HOST_ONLY __host__
#define SOA_DEVICE_ONLY __device__
#define SOA_HOST_DEVICE __host__ __device__
#define SOA_INLINE __forceinline__
#else
#define SOA_HOST_ONLY
#define SOA_DEVICE_ONLY
#define SOA_HOST_DEVICE
#define SOA_INLINE inline __attribute__((always_inline))
#endif

// Exception throwing (or willful crash in kernels)
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)

#define SOA_THROW_OUT_OF_RANGE(A, I, R)                                     \
  {                                                                         \
    if constexpr (decltype(I)::mode == cms::soa::RangeChecking::extended) { \
      printf("%s: index %d out of range %d at file %s line %d\n",           \
             (A),                                                           \
             (I.value_),                                                    \
             (R),                                                           \
             (I.location_.file_name()),                                     \
             (I.location_.line()));                                         \
    } else {                                                                \
      printf("%s: index %d out of range %d\n", (A), (I.value_), (R));       \
    }                                                                       \
    __trap();                                                               \
  }

#elif defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)

#define SOA_THROW_OUT_OF_RANGE(A, I, R)                                     \
  {                                                                         \
    if constexpr (decltype(I)::mode == cms::soa::RangeChecking::extended) { \
      printf("%s: index %d out of range %d at file %s line %d\n",           \
             (A),                                                           \
             (I.value_),                                                    \
             (R),                                                           \
             (I.location_.file_name()),                                     \
             (I.location_.line()));                                         \
    } else {                                                                \
      printf("%s: index %d out of range %d\n", (A), (I.value_), (R));       \
    }                                                                       \
    abort();                                                                \
  }

#else
#define SOA_THROW_OUT_OF_RANGE(A, I, R)                                       \
  {                                                                           \
    cms::soa::detail::throwOutOfRangeError<decltype(I)::mode>((A), (I), (R)); \
  }
#endif

/* declare "scalars" (one value shared across the whole SoA) and "columns" (one value per element) */
#define _VALUE_TYPE_SCALAR 0
#define _VALUE_TYPE_COLUMN 1
#define _VALUE_TYPE_EIGEN_COLUMN 2
#define _VALUE_TYPE_METHOD 3
#define _VALUE_TYPE_CONST_METHOD 4
#define _VALUE_TYPE_BLOCK 5
#define _VALUE_TYPE_VIEW_METHOD 6
#define _VALUE_TYPE_CONST_VIEW_METHOD 7

#define _SOA_IS_METHOD_3 ~, 1
#define _SOA_IS_CONST_METHOD_4 ~, 1
#define _SOA_IS_BLOCK_5 ~, 1
#define _SOA_IS_VIEW_METHOD_6 ~, 1
#define _SOA_IS_CONST_VIEW_METHOD_7 ~, 1

#define _SOA_NONE(...)
#define _SOA_PICK_0(SPEC, M, ...) M SPEC          // SCALAR
#define _SOA_PICK_1(SPEC, _0, M, ...) M SPEC      // COLUMN
#define _SOA_PICK_2(SPEC, _0, _1, M, ...) M SPEC  // EIGEN_COLUMN
#define _SOA_PICK_3(...)
#define _SOA_PICK_4(...)
#define _SOA_PICK_5(...)
#define _SOA_PICK_6(...)
#define _SOA_PICK_7(...)

#define SOA_SCALAR(TYPE, NAME) (_VALUE_TYPE_SCALAR, TYPE, NAME)
#define SOA_COLUMN(TYPE, NAME) (_VALUE_TYPE_COLUMN, TYPE, NAME)
#define SOA_EIGEN_COLUMN(TYPE, NAME) (_VALUE_TYPE_EIGEN_COLUMN, TYPE, NAME)
#define SOA_ELEMENT_METHODS(...) (_VALUE_TYPE_METHOD, _, (__VA_ARGS__))
#define SOA_CONST_ELEMENT_METHODS(...) (_VALUE_TYPE_CONST_METHOD, _, (__VA_ARGS__))
#define SOA_BLOCK(NAME, LAYOUT_NAME) (_VALUE_TYPE_BLOCK, NAME, LAYOUT_NAME)
#define SOA_VIEW_METHODS(...) (_VALUE_TYPE_VIEW_METHOD, _, (__VA_ARGS__))
#define SOA_CONST_VIEW_METHODS(...) (_VALUE_TYPE_CONST_VIEW_METHOD, _, (__VA_ARGS__))

#define _SOA_UNPAREN(...) __VA_ARGS__
/* Expansion of function definitions inside one of the method macros */
#define _SOA_METHOD_BODY(KIND, _, BODY) _SOA_UNPAREN BODY

/* Macro generating customized methods for the element */
#define GENERATE_METHODS(SPEC) _EXEC_IF_METHOD(SPEC, _SOA_METHOD_BODY)
/* Macro generating customized methods for the const element*/
#define GENERATE_CONST_METHODS(SPEC) _EXEC_IF_CONST_METHOD(SPEC, _SOA_METHOD_BODY)
/* Macro generating customized methods for the View of an SoA */
#define GENERATE_VIEW_METHODS(SPEC) _EXEC_IF_VIEW_METHOD(SPEC, _SOA_METHOD_BODY)
/* Macro generating customized methods for the ConstView of an SoA */
#define GENERATE_CONST_VIEW_METHODS(SPEC) _EXEC_IF_CONST_VIEW_METHOD(SPEC, _SOA_METHOD_BODY)

#define _SOA_CHECK_N(x, n, ...) n
#define _SOA_CHECK(...) _SOA_CHECK_N(__VA_ARGS__, 0, )
#define _SOA_IF_1(...) __VA_ARGS__
#define _SOA_IF_0(...)

// Convert a sequence into a comma separated list
#define _SEQ_TO_LIST(SEQ) _SEQ_TO_LIST_FIRST SEQ() /* trailing () terminates the chain */
#define _SEQ_TO_LIST_FIRST(...) __VA_OPT__(__VA_ARGS__ _SEQ_TO_LIST_B)
#define _SEQ_TO_LIST_A(...) __VA_OPT__(, __VA_ARGS__ _SEQ_TO_LIST_B)
#define _SEQ_TO_LIST_B(...) __VA_OPT__(, __VA_ARGS__ _SEQ_TO_LIST_A)

#define _SOA_PARENS ()
#define _SOA_EXPAND(...) _SOA_EXPAND3(__VA_ARGS__)
#define _SOA_EXPAND3(...) _SOA_EXPAND2(_SOA_EXPAND2(_SOA_EXPAND2(_SOA_EXPAND2(__VA_ARGS__))))
#define _SOA_EXPAND2(...) _SOA_EXPAND1(_SOA_EXPAND1(_SOA_EXPAND1(_SOA_EXPAND1(__VA_ARGS__))))
#define _SOA_EXPAND1(...) __VA_ARGS__

// Iteration over maximum of 184 variadic arguments with 8 way unrolling.
// BOOST_PP_SEQ_FOR_EACH allows only 64 and is heavier in macro expansions.
#define _ITERATE_ON_ALL(MACRO, ...) __VA_OPT__(_SOA_EXPAND(_SOA_ITER_1(MACRO, __VA_ARGS__)))

#define _SOA_ITER_1(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_2(M, __VA_ARGS__))
#define _SOA_ITER_2(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_3(M, __VA_ARGS__))
#define _SOA_ITER_3(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_4(M, __VA_ARGS__))
#define _SOA_ITER_4(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_5(M, __VA_ARGS__))
#define _SOA_ITER_5(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_6(M, __VA_ARGS__))
#define _SOA_ITER_6(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_7(M, __VA_ARGS__))
#define _SOA_ITER_7(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_8(M, __VA_ARGS__))
#define _SOA_ITER_8(M, H, ...) M(H) __VA_OPT__(_SOA_ITER_NEXT _SOA_PARENS(M, __VA_ARGS__))
#define _SOA_ITER_NEXT() _SOA_ITER_1

/* Iterate on the macro MACRO and return the result as a comma separated list  */
#define _ITERATE_ON_ALL_COMMA(MACRO, ...) _SEQ_TO_LIST(_ITERATE_ON_ALL(MACRO, __VA_ARGS__))

#define _SOA_GET_0(a, ...) a
#define _SOA_KIND(SPEC) _SOA_GET_0 SPEC

#define _SOA_SWITCH(SPEC, ...) EDM_CONCATENATE(_SOA_PICK_, _SOA_KIND(SPEC))(SPEC, __VA_ARGS__)
#define _SOA_SWITCH_ALL(SPEC, M) _SOA_SWITCH(SPEC, M, M, M)
#define _SOA_SWITCH_NON_SCALAR(SPEC, M) _SOA_SWITCH(SPEC, _SOA_NONE, M, M)

#define _SOA_IS_METHOD(SPEC) _SOA_CHECK(EDM_CONCATENATE(_SOA_IS_METHOD_, _SOA_KIND(SPEC)))
#define _EXEC_IF_METHOD(SPEC, M) EDM_CONCATENATE(_SOA_IF_, _SOA_IS_METHOD(SPEC))(M SPEC)

#define _SOA_IS_CONST_METHOD(SPEC) _SOA_CHECK(EDM_CONCATENATE(_SOA_IS_CONST_METHOD_, _SOA_KIND(SPEC)))
#define _EXEC_IF_CONST_METHOD(SPEC, M) EDM_CONCATENATE(_SOA_IF_, _SOA_IS_CONST_METHOD(SPEC))(M SPEC)

#define _SOA_IS_VIEW_METHOD(SPEC) _SOA_CHECK(EDM_CONCATENATE(_SOA_IS_VIEW_METHOD_, _SOA_KIND(SPEC)))
#define _EXEC_IF_VIEW_METHOD(SPEC, M) EDM_CONCATENATE(_SOA_IF_, _SOA_IS_VIEW_METHOD(SPEC))(M SPEC)

#define _SOA_IS_CONST_VIEW_METHOD(SPEC) _SOA_CHECK(EDM_CONCATENATE(_SOA_IS_CONST_VIEW_METHOD_, _SOA_KIND(SPEC)))
#define _EXEC_IF_CONST_VIEW_METHOD(SPEC, M) EDM_CONCATENATE(_SOA_IF_, _SOA_IS_CONST_VIEW_METHOD(SPEC))(M SPEC)

#define _SOA_IS_BLOCK(SPEC) _SOA_CHECK(EDM_CONCATENATE(_SOA_IS_BLOCK_, _SOA_KIND(SPEC)))
#define _EXEC_IF_BLOCK(SPEC, M) EDM_CONCATENATE(_SOA_IF_, _SOA_IS_BLOCK(SPEC))(M SPEC)

/* Produces text input token if input sequence is not empty */
#define _APPEND_TOKEN(SEQ, PARAM_NAME) _APPEND_TOKEN_I(PARAM_NAME, SEQ)
#define _APPEND_TOKEN_I(PARAM_NAME, ...) __VA_OPT__(PARAM_NAME)

/* Appends comma if input sequence is not empty */
#define _APPEND_COMMA(SEQ) _APPEND_COMMA_I(SEQ)
#define _APPEND_COMMA_I(...) __VA_OPT__(, _SEQ_TO_LIST(__VA_ARGS__))

/* Appends list initializer token ":" if input sequence is not empty */
#define _APPEND_LIST_INIT(SEQ) _APPEND_LIST_INIT_I(SEQ)
#define _APPEND_LIST_INIT_I(...) __VA_OPT__( : _SEQ_TO_LIST(__VA_ARGS__))

/* The size type need to be "hardcoded" in the template parameters for classes serialized by ROOT */
/* In practice, using a typedef as a template parameter to the Layout or its ViewTemplateFreeParams member
 * declaration fails ROOT dictionary generation.  */
#define CMS_SOA_BYTE_SIZE_TYPE std::size_t

namespace cms::soa {

  // size_type for indices. Compatible with ROOT Int_t, but limited to 2G entries
  using size_type = cms_int32_t;
  // byte_size_type for byte counts. Not creating an artificial limit (and not ROOT serialized).
  using byte_size_type = CMS_SOA_BYTE_SIZE_TYPE;

  enum class SoAColumnType {
    scalar = _VALUE_TYPE_SCALAR,
    column = _VALUE_TYPE_COLUMN,
    eigen = _VALUE_TYPE_EIGEN_COLUMN
  };

  namespace RestrictQualify {
    constexpr bool enabled = true;
    constexpr bool disabled = false;
    constexpr bool Default = enabled;
  }  // namespace RestrictQualify

  namespace RangeChecking {

    enum class Mode { Disabled, Enabled, Extended };

    constexpr Mode disabled = Mode::Disabled;
    constexpr Mode enabled = Mode::Enabled;
    constexpr Mode extended = Mode::Extended;

    constexpr Mode Default = enabled;

  }  // namespace RangeChecking

  template <typename T, bool RESTRICT_QUALIFY>
  struct add_restrict {};

  template <typename T>
  struct add_restrict<T, RestrictQualify::enabled> {
    using Value = T;
    using Pointer = T* __restrict__;
    using Reference = T& __restrict__;
    using ConstValue = const T;
    using PointerToConst = const T* __restrict__;
    using ReferenceToConst = const T& __restrict__;
  };

  template <typename T>
  struct add_restrict<T, RestrictQualify::disabled> {
    using Value = T;
    using Pointer = T*;
    using Reference = T&;
    using ConstValue = const T;
    using PointerToConst = const T*;
    using ReferenceToConst = const T&;
  };

  // Stride type for the Eigen::Map objects that give access to the elements of an Eigen column.
  //
  // The elements of a matrix in an Eigen column are stored "stride" positions apart, with the stride known only at
  // runtime. Eigen describes this layout with Eigen::InnerStride<Eigen::Dynamic>.
  // See https://github.com/PX4/eigen/blob/master/Eigen/src/Core/Stride.h for more information
  // This class replaces it so that the SoA headers do not depend on Eigen;
  // the Map type itself comes from C::StridedMapType<DynamicInnerStride>.
  // The Eigen stride class uses std::ptrdiff_t for indexing by default, hence used here to match what eigen expects
  // See https://github.com/PX4/eigen/blob/master/Eigen/src/Core/util/Macros.h#L336
  class DynamicInnerStride {
  public:
    enum {
      InnerStrideAtCompileTime = -1,  // -1 means that the inner stride can be set dynamically at runtime
      OuterStrideAtCompileTime = 0    // 0 means that the outer stride is hard fixed to 0 and can not be changed
    };

    SOA_HOST_DEVICE SOA_INLINE constexpr explicit DynamicInnerStride(byte_size_type inner) noexcept
        : inner_(static_cast<std::ptrdiff_t>(inner)) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr std::ptrdiff_t outer() const noexcept { return OuterStrideAtCompileTime; }
    SOA_HOST_DEVICE SOA_INLINE constexpr std::ptrdiff_t inner() const noexcept { return inner_; }

  private:
    const std::ptrdiff_t inner_;
  };

  // Templated parameter sets for scalars, columns and Eigen columns
  template <SoAColumnType COLUMN_TYPE, typename T>
  struct SoAParametersImpl {
    static constexpr SoAColumnType columnType = COLUMN_TYPE;

    using ValueType = std::remove_cvref_t<T>;
    using ScalarType = T;

    using ConstType = SoAParametersImpl<columnType, const ValueType>;
    friend ConstType;

    // default constructor
    SoAParametersImpl() = default;

    // constructor from address and size
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl(ScalarType* addr) : addr_(addr) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl(SoAParametersImpl<COLUMN_TYPE, ValueType> const& params)
        : addr_(const_cast<ScalarType*>(params.addr_)) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr ScalarType* data() const { return addr_; }

  public:
    // scalar or column
    ScalarType* addr_ = nullptr;
  };

  // Templated parameter specialisation for Eigen columns
  template <typename T>
  struct SoAParametersImpl<SoAColumnType::eigen, T> {
    static constexpr SoAColumnType columnType = SoAColumnType::eigen;

    using ValueType = std::remove_cvref_t<T>;
    using ScalarType = typename T::Scalar;

    using ConstType = SoAParametersImpl<columnType, const ValueType>;
    friend ConstType;

    // default constructor
    SoAParametersImpl() = default;

    // constructor from individual address, stride and size
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl(ScalarType* addr, byte_size_type stride)
        : addr_(addr), stride_(stride) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl(
        SoAParametersImpl<SoAColumnType::eigen, ValueType> const& params)
        : addr_(const_cast<ScalarType*>(params.addr_)), stride_(params.stride_) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr ScalarType* data() const { return addr_; }
    SOA_HOST_DEVICE SOA_INLINE constexpr byte_size_type stride() const { return stride_; }

  public:
    // address, stride and size
    ScalarType* addr_ = nullptr;
    byte_size_type stride_ = 0;
  };

  template <SoAColumnType COLUMN_TYPE, typename T>
    requires std::same_as<std::remove_const_t<T>, T>
  using SoAConstParametersImpl = SoAParametersImpl<COLUMN_TYPE, const T>;

  // Helper converting a const parameter set to a non-const parameter set, to be used only in the constructor of non-const "element"
  namespace {
    template <typename T>
    constexpr inline std::remove_const_t<T>* non_const_ptr(T* p) {
      return const_cast<std::remove_const_t<T>*>(p);
    }
  }  // namespace

  template <SoAColumnType COLUMN_TYPE, typename T>
  SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl<COLUMN_TYPE, T> const_cast_SoAParametersImpl(
      SoAConstParametersImpl<COLUMN_TYPE, T> const& o) {
    return SoAParametersImpl<COLUMN_TYPE, T>{non_const_ptr(o.addr_)};
  }

  template <typename T>
  SOA_HOST_DEVICE SOA_INLINE constexpr SoAParametersImpl<SoAColumnType::eigen, T> const_cast_SoAParametersImpl(
      SoAConstParametersImpl<SoAColumnType::eigen, T> const& o) {
    return SoAParametersImpl<SoAColumnType::eigen, T>{non_const_ptr(o.addr_), o.stride_};
  }

  // Helper template managing the value at index idx within a column.
  // The optional compile time alignment parameter enables informing the
  // compiler of alignment (enforced by caller).
  template <SoAColumnType COLUMN_TYPE,
            typename T,
            byte_size_type ALIGNMENT,
            bool RESTRICT_QUALIFY = RestrictQualify::disabled>
  class SoAValue {
    // Eigen is implemented in a specialization
    static_assert(COLUMN_TYPE != SoAColumnType::eigen);

  public:
    using Restr = add_restrict<T, RESTRICT_QUALIFY>;
    using Val = typename Restr::Value;
    using Ptr = typename Restr::Pointer;
    using Ref = typename Restr::Reference;
    using PtrToConst = typename Restr::PointerToConst;
    using RefToConst = typename Restr::ReferenceToConst;

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAValue(size_type i, T* col) : idx_(i), col_(col) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAValue(size_type i, SoAParametersImpl<COLUMN_TYPE, T> params)
        : idx_(i), col_(params.addr_) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr Ref operator()() {
      // Ptr type will add the restrict qualifyer if needed
      Ptr col = col_;
      return col[idx_];
    }

    SOA_HOST_DEVICE SOA_INLINE constexpr RefToConst operator()() const {
      // PtrToConst type will add the restrict qualifyer if needed
      PtrToConst col = col_;
      return col[idx_];
    }

    SOA_HOST_DEVICE SOA_INLINE constexpr Ptr operator&() { return &col_[idx_]; }

    SOA_HOST_DEVICE SOA_INLINE constexpr PtrToConst operator&() const { return &col_[idx_]; }

    /* This was an attempt to implement the syntax
     *
     *     old_value = view.x
     *     view.x = new_value
     *
     * instead of
     *
     *     old_value = view.x()
     *     view.x() = new_value
     *
     *  but it was found to break in some corner cases.
     *  We keep them commented out for the time being.

    SOA_HOST_DEVICE SOA_INLINE operator T&() { return col_[idx_]; }

    template <typename T2>
    SOA_HOST_DEVICE SOA_INLINE Ref operator=(const T2& v) {
      return col_[idx_] = v;
    }
    */

    using valueType = Val;

    static constexpr auto valueSize = sizeof(T);

  private:
    size_type idx_;
    T* col_;
  };

  // Helper template managing an Eigen-type value at index idx within a column.
  template <class C, byte_size_type ALIGNMENT, bool RESTRICT_QUALIFY>
  class SoAValue<SoAColumnType::eigen, C, ALIGNMENT, RESTRICT_QUALIFY> {
  public:
    using Type = C;
    using StrideT = DynamicInnerStride;
    using MapType = typename C::template StridedMapType<StrideT>::type;
    using CMapType = const typename C::template StridedConstMapType<StrideT>::type;
    using Restr = add_restrict<typename C::Scalar, RESTRICT_QUALIFY>;
    using Val = typename Restr::Value;
    using Ptr = typename Restr::Pointer;
    using Ref = typename Restr::Reference;
    using PtrToConst = typename Restr::PointerToConst;
    using RefToConst = typename Restr::ReferenceToConst;

    SOA_HOST_DEVICE SOA_INLINE SoAValue(size_type i, typename C::Scalar* col, byte_size_type stride)
        : val_(col + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(stride)),
          crCol_(col),
          cVal_(crCol_ + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(stride)),
          stride_(stride) {}

    SOA_HOST_DEVICE SOA_INLINE SoAValue(size_type i, SoAParametersImpl<SoAColumnType::eigen, C> params)
        : val_(params.addr_ + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(params.stride_)),
          crCol_(params.addr_),
          cVal_(crCol_ + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(params.stride_)),
          stride_(params.stride_) {}

    SOA_HOST_DEVICE SOA_INLINE MapType& operator()() { return val_; }

    SOA_HOST_DEVICE SOA_INLINE const CMapType& operator()() const { return cVal_; }

    SOA_HOST_DEVICE SOA_INLINE operator C() { return val_; }

    SOA_HOST_DEVICE SOA_INLINE operator const C() const { return cVal_; }

    SOA_HOST_DEVICE SOA_INLINE C* operator&() { return &val_; }

    SOA_HOST_DEVICE SOA_INLINE const C* operator&() const { return &cVal_; }

    template <class C2>
    SOA_HOST_DEVICE SOA_INLINE MapType& operator=(const C2& v) {
      return val_ = v;
    }

    using ValueType = typename C::Scalar;
    static constexpr auto valueSize = sizeof(typename C::Scalar);
    SOA_HOST_DEVICE SOA_INLINE byte_size_type stride() const { return stride_; }

  private:
    MapType val_;
    const Ptr crCol_;
    CMapType cVal_;
    byte_size_type stride_;
  };

  // Helper template managing a const value at index idx within a column.
  template <SoAColumnType COLUMN_TYPE,
            typename T,
            byte_size_type ALIGNMENT,
            bool RESTRICT_QUALIFY = RestrictQualify::disabled>
  class SoAConstValue {
    // Eigen is implemented in a specialization
    static_assert(COLUMN_TYPE != SoAColumnType::eigen);

  public:
    using Restr = add_restrict<T, RESTRICT_QUALIFY>;
    using Val = typename Restr::Value;
    using Ptr = typename Restr::Pointer;
    using Ref = typename Restr::Reference;
    using PtrToConst = typename Restr::PointerToConst;
    using RefToConst = typename Restr::ReferenceToConst;
    using Params = SoAParametersImpl<COLUMN_TYPE, T>;
    using ConstParams = SoAConstParametersImpl<COLUMN_TYPE, T>;

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAConstValue(size_type i, const T* col) : idx_(i), col_(col) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAConstValue(size_type i, SoAParametersImpl<COLUMN_TYPE, T> params)
        : idx_(i), col_(params.addr_) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr SoAConstValue(size_type i, SoAConstParametersImpl<COLUMN_TYPE, T> params)
        : idx_(i), col_(params.addr_) {}

    SOA_HOST_DEVICE SOA_INLINE constexpr RefToConst operator()() const {
      // Ptr type will add the restrict qualifyer if needed
      PtrToConst col = col_;
      return col[idx_];
    }

    SOA_HOST_DEVICE SOA_INLINE constexpr const T* operator&() const { return &col_[idx_]; }

    /* This was an attempt to implement the syntax
     *
     *     old_value = view.x
     *
     * instead of
     *
     *     old_value = view.x()
     *
     *  but it was found to break in some corner cases.
     *  We keep them commented out for the time being.

    SOA_HOST_DEVICE SOA_INLINE operator T&() { return col_[idx_]; }
    */

    using valueType = T;
    static constexpr auto valueSize = sizeof(T);

  private:
    size_type idx_;
    const T* col_;
  };

  // Helper template managing a const Eigen-type value at index idx within a column.
  template <class C, byte_size_type ALIGNMENT, bool RESTRICT_QUALIFY>
  class SoAConstValue<SoAColumnType::eigen, C, ALIGNMENT, RESTRICT_QUALIFY> {
  public:
    using Type = C;
    using StrideT = DynamicInnerStride;
    using CMapType = const typename C::template StridedConstMapType<StrideT>::type;
    using RefToConst = const CMapType&;
    using ConstParams = SoAConstParametersImpl<SoAColumnType::eigen, C>;

    SOA_HOST_DEVICE SOA_INLINE SoAConstValue(size_type i, typename C::Scalar* col, byte_size_type stride)
        : crCol_(col),
          cVal_(crCol_ + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(stride)),
          stride_(stride) {}

    SOA_HOST_DEVICE SOA_INLINE SoAConstValue(size_type i, SoAConstParametersImpl<SoAColumnType::eigen, C> params)
        : crCol_(params.addr_),
          cVal_(crCol_ + i, C::RowsAtCompileTime, C::ColsAtCompileTime, StrideT(params.stride_)),
          stride_(params.stride_) {}

    SOA_HOST_DEVICE SOA_INLINE const CMapType& operator()() const { return cVal_; }

    SOA_HOST_DEVICE SOA_INLINE operator const C() const { return cVal_; }

    SOA_HOST_DEVICE SOA_INLINE const C* operator&() const { return &cVal_; }

    using ValueType = typename C::Scalar;
    static constexpr auto valueSize = sizeof(typename C::Scalar);

    SOA_HOST_DEVICE SOA_INLINE byte_size_type stride() const { return stride_; }

  private:
    const typename C::Scalar* __restrict__ crCol_;
    CMapType cVal_;
    byte_size_type stride_;
  };

  // Helper function to compute aligned size
  // this is an integer division -> it rounds size to the next multiple of alignment
  constexpr inline byte_size_type alignSize(byte_size_type size, byte_size_type alignment) {
    assert(alignment > 0 && "Alignment for SoA must be > 0");
    return ((size + alignment - 1) / alignment) * alignment;
  }

  /* Column accessors: templates implementing the global accesors (soa::x() and soa::x(index) */
  enum class SoAAccessType : bool { mutableAccess, constAccess };

  template <typename, SoAColumnType, SoAAccessType, byte_size_type, bool>
  struct SoAColumnAccessorsImpl {};

  // TODO from Eric Cano:
  //   - add alignment support
  //   - SFINAE-based const/non const variants

  // Column
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::column, SoAAccessType::mutableAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAParametersImpl<SoAColumnType::column, T>& params, size_type elements)
        : params_(params), elements_(elements) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr std::span<T> operator()() { return std::span<T>(params_.addr_, elements_); }

    using NoParamReturnType = std::span<T>;
    using ParamReturnType = T&;
    SOA_HOST_DEVICE SOA_INLINE constexpr T& operator()(size_type index) { return params_.addr_[index]; }

  private:
    SoAParametersImpl<SoAColumnType::column, T> params_;
    size_type elements_ = 0;
  };

  // Const column
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::column, SoAAccessType::constAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAConstParametersImpl<SoAColumnType::column, T>& params, size_type elements)
        : params_(params), elements_(elements) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr std::span<const T> operator()() const {
      return std::span<const T>(params_.addr_, elements_);
    }
    using NoParamReturnType = std::span<const T>;
    using ParamReturnType = const T&;
    SOA_HOST_DEVICE SOA_INLINE constexpr T const& operator()(size_type index) const { return params_.addr_[index]; }

  private:
    SoAConstParametersImpl<SoAColumnType::column, T> params_;
    const size_type elements_ = 0;
  };

  // Scalar
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::scalar, SoAAccessType::mutableAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAParametersImpl<SoAColumnType::scalar, T>& params, size_type /* elements */ = 0)
        : params_(params) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr T& operator()() { return *params_.addr_; }
    using NoParamReturnType = T&;
    using ParamReturnType = void;
    SOA_HOST_DEVICE SOA_INLINE void operator()(size_type index) const {
      assert(false && "Indexed access impossible for SoA scalars.");
    }

  private:
    SoAParametersImpl<SoAColumnType::scalar, T> params_;
  };

  // Const scalar
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::scalar, SoAAccessType::constAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAConstParametersImpl<SoAColumnType::scalar, T>& params, size_type /* elements */ = 0)
        : params_(params) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr T const& operator()() const { return *params_.addr_; }
    using NoParamReturnType = T const&;
    using ParamReturnType = void;
    SOA_HOST_DEVICE SOA_INLINE void operator()(size_type index) const {
      assert(false && "Indexed access impossible for SoA scalars.");
    }

  private:
    SoAConstParametersImpl<SoAColumnType::scalar, T> params_;
  };

  // Eigen-type
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::eigen, SoAAccessType::mutableAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAParametersImpl<SoAColumnType::eigen, T>& params, size_type elements)
        : params_(params), elements_(elements) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr std::span<typename T::Scalar> operator()() {
      // TODO: span is the wrong container here, This needs to be a custom container which returns Eigen::Map objects
      // assert(false && "Span access not supported at the moment for EIGEN columns.");
      const byte_size_type elementsWithPadding =
          cms::soa::alignSize(elements_ * sizeof(typename T::Scalar), alignment) / sizeof(typename T::Scalar) *
          T::RowsAtCompileTime * T::ColsAtCompileTime;
      return std::span<typename T::Scalar>(params_.addr_, elementsWithPadding);
    }
    using NoParamReturnType = std::span<typename T::Scalar>;
    using ParamReturnType = typename SoAValue<SoAColumnType::eigen, T, alignment, restrictQualify>::MapType;
    SOA_HOST_DEVICE SOA_INLINE ParamReturnType operator()(size_type index) {
      return SoAValue<SoAColumnType::eigen, T, alignment, restrictQualify>(index, params_)();
    }

  private:
    SoAParametersImpl<SoAColumnType::eigen, T> params_;
    size_type elements_ = 0;
  };

  // Const Eigen-type
  template <typename T, byte_size_type alignment, bool restrictQualify>
  struct SoAColumnAccessorsImpl<T, SoAColumnType::eigen, SoAAccessType::constAccess, alignment, restrictQualify> {
    SOA_HOST_DEVICE SOA_INLINE constexpr SoAColumnAccessorsImpl(
        const SoAConstParametersImpl<SoAColumnType::eigen, T>& params, size_type elements)
        : params_(params), elements_(elements) {}
    SOA_HOST_DEVICE SOA_INLINE constexpr std::span<typename T::Scalar const> operator()() const {
      // TODO: span is the wrong container here, This needs to be a custom container which returns Eigen::Map objects
      // assert(false && "Span access not supported at the moment for EIGEN columns.");
      const byte_size_type elementsWithPadding =
          cms::soa::alignSize(elements_ * sizeof(typename T::Scalar), alignment) / sizeof(typename T::Scalar) *
          T::RowsAtCompileTime * T::ColsAtCompileTime;
      return std::span<typename T::Scalar const>(params_.addr_, elementsWithPadding);
    }
    using NoParamReturnType = std::span<typename T::Scalar const>;
    using ParamReturnType = typename SoAValue<SoAColumnType::eigen, T, alignment, restrictQualify>::CMapType;
    SOA_HOST_DEVICE SOA_INLINE ParamReturnType operator()(size_type index) const {
      return SoAConstValue<SoAColumnType::eigen, T, alignment, restrictQualify>(index, params_)();
    }

  private:
    SoAConstParametersImpl<SoAColumnType::eigen, T> params_;
    const size_type elements_ = 0;
  };

  /* Enum parameters allowing templated control of layout/view behaviors */
  /* Alignment enforcement verifies every column is aligned, and
   * hints the compiler that it can expect column pointers to be aligned */
  struct AlignmentEnforcement {
    static constexpr bool relaxed = false;
    static constexpr bool enforced = true;
  };

  struct CacheLineSize {
    static constexpr byte_size_type NvidiaGPU = 128;
    static constexpr byte_size_type IntelCPU = 64;
    static constexpr byte_size_type AMDCPU = 64;
    static constexpr byte_size_type ARMCPU = 64;
    static constexpr byte_size_type defaultSize = NvidiaGPU;
  };

}  // namespace cms::soa

// Small wrapper for stream insertion of SoA printing
template <typename SOA,
          typename SFINAE =
              typename std::enable_if_t<std::is_invocable_v<decltype(&SOA::soaToStreamInternal), SOA&, std::ostream&>>>
SOA_HOST_ONLY std::ostream& operator<<(std::ostream& os, const SOA& soa) {
  soa.soaToStreamInternal(os);
  return os;
}

namespace cms::soa::detail {

  template <RangeChecking::Mode M>
  struct IndexWithSourceLocation {
    static constexpr auto mode = M;

    SOA_HOST_DEVICE constexpr IndexWithSourceLocation(cms::soa::size_type value) noexcept : value_{value} {}

    cms::soa::size_type value_;
  };

  template <RangeChecking::Mode M>
    requires(M == RangeChecking::extended)
  struct IndexWithSourceLocation<M> {
    static constexpr auto mode = M;

    SOA_HOST_DEVICE constexpr IndexWithSourceLocation(
        cms::soa::size_type value, std::source_location location = std::source_location::current()) noexcept
        : value_{value}, location_{location} {}

    cms::soa::size_type value_;
    std::source_location location_;
  };

  template <RangeChecking::Mode M>
  [[noreturn]] void throwOutOfRangeError(const char* message,
                                         const IndexWithSourceLocation<M>& index,
                                         cms::soa::size_type range);

  [[noreturn]] void throwRuntimeError(const char* message);

  template <typename T>
  SOA_INLINE void checkAlignment(const T* addr, byte_size_type alignment, const char* message) {
    if (reinterpret_cast<uintptr_t>(addr) % alignment)
      throwRuntimeError(message);
  }

  template <typename ColumnType>
  struct PrintColumn;

  // Helper struct for streaming columns
  template <typename T>
  struct PrintColumn<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>> {
    void operator()(std::ostream& soa_impl_os,
                    std::string_view name,
                    cms::soa::byte_size_type& soa_impl_offset,
                    cms::soa::size_type,
                    cms::soa::byte_size_type alignment) {
      const auto size = sizeof(T);
      soa_impl_os << " Scalar " << name << " at offset " << soa_impl_offset << " has size " << size << " and padding "
                  << cms::soa::alignSize(size, alignment) - size << std::endl;
      soa_impl_offset += cms::soa::alignSize(size, alignment);
    }
  };

  template <typename T>
  struct PrintColumn<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>> {
    void operator()(std::ostream& soa_impl_os,
                    std::string_view name,
                    cms::soa::byte_size_type& soa_impl_offset,
                    cms::soa::size_type elements,
                    cms::soa::byte_size_type alignment) {
      const auto size = sizeof(T) * elements;
      soa_impl_os << " Column " << name << " at offset " << soa_impl_offset << " has size " << size << " and padding "
                  << cms::soa::alignSize(size, alignment) - size << std::endl;
      soa_impl_offset += cms::soa::alignSize(size, alignment);
    }
  };

  template <typename T>
  struct PrintColumn<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>> {
    void operator()(std::ostream& soa_impl_os,
                    std::string_view name,
                    cms::soa::byte_size_type& soa_impl_offset,
                    cms::soa::size_type elements,
                    cms::soa::byte_size_type alignment) {
      const auto size = elements * sizeof(typename T::Scalar);
      soa_impl_os << " Eigen value " << name << " at offset " << soa_impl_offset << " has dimension "
                  << "(" << T::RowsAtCompileTime << " x " << T::ColsAtCompileTime << ")"
                  << " and per column size " << size << " and padding " << cms::soa::alignSize(size, alignment) - size
                  << std::endl;
      soa_impl_offset += cms::soa::alignSize(size, alignment) * T::RowsAtCompileTime * T::ColsAtCompileTime;
    }
  };

  // Helper struct for computing the pitch of each column
  template <typename ColumnType>
  struct ComputePitch;

  template <typename T>
  struct ComputePitch<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>> {
    SOA_HOST_DEVICE constexpr cms::soa::byte_size_type operator()(cms::soa::size_type,
                                                                  cms::soa::byte_size_type alignment) const {
      return cms::soa::alignSize(sizeof(T), alignment);
    }
  };

  template <typename T>
  struct ComputePitch<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>> {
    SOA_HOST_DEVICE constexpr cms::soa::byte_size_type operator()(cms::soa::size_type elements,
                                                                  cms::soa::byte_size_type alignment) const {
      return cms::soa::alignSize(elements * sizeof(T), alignment);
    }
  };

  template <typename T>
  struct ComputePitch<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>> {
    SOA_HOST_DEVICE constexpr cms::soa::byte_size_type operator()(cms::soa::size_type elements,
                                                                  cms::soa::byte_size_type alignment) const {
      return cms::soa::alignSize(elements * sizeof(typename T::Scalar), alignment) * T::RowsAtCompileTime *
             T::ColsAtCompileTime;
    }
  };

  // Helper type trait for obtaining the underlying type of an enum, or the type itself if it's not an enum
  template <typename T>
  struct EnumTraits {
    using type = T;
    using value_type = T;
  };

  template <typename T>
    requires std::is_enum_v<T>
  struct EnumTraits<T> {
    using type = T;
    using value_type = std::underlying_type_t<T>;
  };

  template <typename T>
  SOA_HOST_ONLY SOA_INLINE void zeroInitialiseColumn(T* ptr, const cms::soa::size_type elements) {
    if (elements > 0) {
      if constexpr (std::is_trivial_v<T> && !std::is_pointer_v<T>) {
        memset(ptr, 0x00, sizeof(T) * elements);
      } else {
        std::fill_n(ptr, elements, T{});
      }
    }
  }

  template <typename ColumnType>
  struct ZeroInitialise;

  template <typename T>
  struct ZeroInitialise<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>> {
    SOA_HOST_ONLY SOA_INLINE void operator()(EnumTraits<T>::value_type* ptr) const {
      zeroInitialiseColumn<typename EnumTraits<T>::value_type>(ptr, 1);
    }
  };

  template <typename T>
  struct ZeroInitialise<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>> {
    SOA_HOST_ONLY SOA_INLINE void operator()(EnumTraits<T>::value_type* ptr, const cms::soa::size_type elements) const {
      zeroInitialiseColumn<typename EnumTraits<T>::value_type>(ptr, elements);
    }
  };

  template <typename T>
  struct ZeroInitialise<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>> {
    SOA_HOST_ONLY SOA_INLINE void operator()(typename T::Scalar* ptr,
                                             const cms::soa::size_type elements,
                                             const cms::soa::byte_size_type stride) const {
      if (elements > 0) {
        if constexpr (std::is_trivial_v<typename T::Scalar> && !std::is_pointer_v<typename T::Scalar>) {
          memset(ptr, 0x00, sizeof(typename T::Scalar) * stride * T::RowsAtCompileTime * T::ColsAtCompileTime);
        } else {
          for (int i = 0; i < T::RowsAtCompileTime * T::ColsAtCompileTime; ++i) {
            std::fill_n(ptr + i * stride, elements, T{});
          }
        }
      }
    }
  };

  // Helper type trait for obtaining a span type for a column
  template <typename ColumnType>
  struct GetSpanType;

  template <typename T>
  struct GetSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>> {
    using type = std::span<T, 1>;
  };

  template <typename T>
  struct GetSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>> {
    using type = std::span<T>;
  };

  template <typename T>
  struct GetSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>> {
    using type = std::span<typename T::Scalar>;
  };

  template <typename ColumnType>
  using SpanType = GetSpanType<ColumnType>::type;

  // Helper type trait for obtaining a const-span type for a column
  template <typename ColumnType>
  struct GetConstSpanType;

  template <typename T>
  struct GetConstSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>> {
    using type = std::span<std::add_const_t<T>, 1>;
  };

  template <typename T>
  struct GetConstSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>> {
    using type = std::span<std::add_const_t<T>>;
  };

  template <typename T>
  struct GetConstSpanType<cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>> {
    using type = std::span<std::add_const_t<typename T::Scalar>>;
  };

  template <typename ColumnType>
  using ConstSpanType = GetConstSpanType<ColumnType>::type;

  // Helper functions for constructing a span from a column
  template <typename T>
  constexpr auto getSpanToColumn(const cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::scalar, T>& column,
                                 cms::soa::size_type,
                                 cms::soa::byte_size_type alignment) {
    return std::span(column.addr_, 1);
  }

  template <typename T>
  constexpr auto getSpanToColumn(const cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::column, T>& column,
                                 cms::soa::size_type elements,
                                 cms::soa::byte_size_type alignment) {
    return std::span(column.addr_, elements);
  }

  template <typename T>
  constexpr auto getSpanToColumn(const cms::soa::SoAParametersImpl<cms::soa::SoAColumnType::eigen, T>& column,
                                 cms::soa::size_type elements,
                                 cms::soa::byte_size_type alignment) {
    return std::span(column.addr_,
                     cms::soa::alignSize(elements * sizeof(typename T::Scalar), alignment) * T::RowsAtCompileTime *
                         T::ColsAtCompileTime / sizeof(typename T::Scalar));
  }

  // Helper function for extracting the number of blocks of a layout.
  // Falls back to 1 if the layout does not define a static member blocksNumberFlat
  template <typename T>
  constexpr size_type nBlocks() {
    if constexpr (requires { T::blocksNumberFlat; })
      return T::blocksNumberFlat;
    else
      return static_cast<size_type>(1);
  }

  // Case 1: type has blocksNumberFlat → returns a sub-array
  template <typename T, size_type N>
    requires requires { T::blocksNumberFlat; }
  [[nodiscard]] constexpr std::array<size_type, T::blocksNumberFlat> extractSegment(
      const std::array<size_type, N>& sizes, size_type offset) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return std::array<size_type, T::blocksNumberFlat>{sizes[offset + I]...};
    }(std::make_index_sequence<T::blocksNumberFlat>{});
  }

  // Case 2: fallback (single block) → returns a scalar
  template <typename T, size_type N>
    requires(!requires { T::blocksNumberFlat; })
  [[nodiscard]] constexpr size_type extractSegment(const std::array<size_type, N>& sizes, size_type offset) {
    return sizes[offset];
  }

}  // namespace cms::soa::detail

#endif  // DataFormats_SoATemplate_interface_SoACommon_h
