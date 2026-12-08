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
    A EDGetToken is created by calls to 'consumes' or 'mayConsume' from an EDM module.
 The EDGetToken can then be used to quickly retrieve data from the edm::Event, edm::LuminosityBlock or edm::Run.
 
The templated form, EDGetTokenT<T, TR>, is the same as EDGetToken except when used to get data the framework
 will skip checking that the type being requested matches the type specified during the 'consumes' or 'mayConsume' call.
 The template parameter T is the type of the data product being requested and TR is the transition in which the data product is being requested.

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
