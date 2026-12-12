#ifndef FWCore_Utilities_EDGetToken_h
#define FWCore_Utilities_EDGetToken_h
// -*- C++ -*-
//
// Package:     FWCore/Utilities
// Class  :     EDGetToken
//
/**\class EDGetToken EDGetToken.h "FWCore/Utilities/interface/EDGetToken.h"

 Description: A Token used to get data from the EDM

 Usage:
    An EDGetToken is obtained from 'consumes' in an EDM module and can be used
  to retrieve data from an edm::Event, edm::LuminosityBlock, edm::Run or edm::ProcessBlock.

  EDGetTokenT<T, TR> also encodes the product type T and the record type TR. The default TR
  denotes event data; edm::Event can also be specified explicitly. Use edm::Run,
  edm::LuminosityBlock or edm::ProcessBlock for products in those records, even when reading
  them during an event. Typed retrieval avoids a runtime check of the requested product type.

  The record type is distinct from TransitionAction, which specifies when the consumption
  occurs. For example, consumes<T, edm::Run, edm::TransitionAction::Event>(tag) declares
  a run product used during an event. The consumes adaptor can instead infer T and TR from
  the destination token, as in EDGetTokenT<T, edm::Run>{consumes<edm::TransitionAction::Event>(tag)}.
  Converting a typed token to EDGetToken erases both types; untyped retrieval cannot enforce
  the record type at compile time.

*/
//
// Original Author:  Chris Jones
//         Created:  Wed, 03 Apr 2013 17:54:11 GMT
//

// system include files

// user include files

// forward declarations
namespace fwlite {
  class EventBase;
}

namespace edm {
  namespace gettoken {
    struct DefaultTransition {};
  }  // namespace gettoken

  class EDConsumerBase;
  template <typename T, typename TR>
  class EDGetTokenT;

  class EDGetToken {
    friend class EDConsumerBase;

  public:
    constexpr EDGetToken() noexcept : m_value{s_uninitializedValue} {}

    template <typename T, typename TR>
    constexpr EDGetToken(EDGetTokenT<T, TR> iOther) noexcept : m_value{iOther.m_value} {}

    constexpr EDGetToken(const EDGetToken&) noexcept = default;
    constexpr EDGetToken(EDGetToken&&) noexcept = default;
    constexpr EDGetToken& operator=(const EDGetToken&) noexcept = default;
    constexpr EDGetToken& operator=(EDGetToken&&) noexcept = default;

    // ---------- const member functions ---------------------
    constexpr unsigned int index() const noexcept { return m_value; }
    constexpr bool isUninitialized() const noexcept { return m_value == s_uninitializedValue; }

  private:
    //for testing
    friend class TestEDGetToken;

    static const unsigned int s_uninitializedValue = 0xFFFFFFFF;

    constexpr explicit EDGetToken(unsigned int iValue) noexcept : m_value(iValue) {}

    // ---------- member data --------------------------------
    unsigned int m_value;
  };

  template <typename T, typename TR = gettoken::DefaultTransition>
  class EDGetTokenT {
    friend class EDConsumerBase;
    friend class EDGetToken;
    friend class ::fwlite::EventBase;

  public:
    constexpr EDGetTokenT() : m_value{s_uninitializedValue} {}

    constexpr EDGetTokenT(const EDGetTokenT<T, TR>&) noexcept = default;
    constexpr EDGetTokenT(EDGetTokenT<T, TR>&&) noexcept = default;
    constexpr EDGetTokenT& operator=(const EDGetTokenT<T, TR>&) noexcept = default;
    constexpr EDGetTokenT& operator=(EDGetTokenT<T, TR>&&) noexcept = default;

    template <typename ADAPTER>
      requires requires(ADAPTER&& a) { a.template consumes<T, TR>(); }
    constexpr explicit EDGetTokenT(ADAPTER&& iAdapter) : EDGetTokenT(iAdapter.template consumes<T, TR>()) {}

    template <typename ADAPTER>
      requires requires(ADAPTER&& a) { a.template consumes<T, TR>(); }
    constexpr EDGetTokenT& operator=(ADAPTER&& iAdapter) {
      EDGetTokenT<T, TR> temp(iAdapter.template consumes<T, TR>());
      m_value = temp.m_value;

      return *this;
    }

    // ---------- const member functions ---------------------
    constexpr unsigned int index() const noexcept { return m_value; }
    constexpr bool isUninitialized() const noexcept { return m_value == s_uninitializedValue; }

  private:
    //for testing
    friend class TestEDGetToken;

    static const unsigned int s_uninitializedValue = 0xFFFFFFFF;

    constexpr explicit EDGetTokenT(unsigned int iValue) noexcept : m_value(iValue) {}

    // ---------- member data --------------------------------
    unsigned int m_value;
  };
}  // namespace edm

#endif
