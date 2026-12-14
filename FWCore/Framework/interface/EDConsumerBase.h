// -*- C++ -*-
#ifndef FWCore_Framework_EDConsumerBase_h
#define FWCore_Framework_EDConsumerBase_h
//
// Package:     FWCore/Framework
// Class  :     EDConsumerBase
//
/**\class edm::EDConsumerBase

 Description: Allows declaration of what data is being consumed

 Usage:
    The EDM modules all inherit from this base class

*/
//
// Original Author:  Chris Jones
//         Created:  Tue, 02 Apr 2013 21:35:53 GMT
//

// system include files
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <array>
#include <cassert>
#include <tuple>
#include <utility>

// user include files
#include "DataFormats/Provenance/interface/ProvenanceFwd.h"
#include "FWCore/Common/interface/FWCoreCommonFwd.h"
#include "FWCore/Framework/interface/ProductResolverIndexAndSkipBit.h"
#include "FWCore/Framework/interface/EventSetupRecordKey.h"
#include "FWCore/Framework/interface/HCTypeTag.h"
#include "FWCore/Framework/interface/DataKey.h"
#include "FWCore/Framework/interface/data_default_record_trait.h"
#include "FWCore/Framework/interface/ModuleConsumesMinimalESInfo.h"
#include "FWCore/ServiceRegistry/interface/ServiceRegistryfwd.h"
#include "FWCore/ServiceRegistry/interface/ModuleConsumesInfo.h"
#include "FWCore/Utilities/interface/BranchType.h"
#include "FWCore/Utilities/interface/ESIndices.h"
#include "FWCore/Utilities/interface/TypeID.h"
#include "FWCore/Utilities/interface/TypeToGet.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/ESGetTokenGeneric.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/SoATuple.h"
#include "FWCore/Utilities/interface/TransitionAction.h"
#include "FWCore/Utilities/interface/ProductResolverIndex.h"
#include "FWCore/Utilities/interface/ProductKindOfType.h"
#include "FWCore/Utilities/interface/ProductLabels.h"

// forward declarations

namespace edm {
  class Event;
  class ProcessBlock;
  class ProductResolverIndexHelper;
  class ConsumesCollector;
  template <TransitionAction Tr>
  class EDConsumerBaseESAdaptor;
  template <TransitionAction Tr>
  class EDConsumerBaseWithTagESAdaptor;
  template <edm::TransitionAction TA>
  class EDConsumerBaseAdaptor;
  template <typename T, edm::TransitionAction TA, typename TR>
  class WillGetIfMatch;

  namespace eventsetup {
    struct ComponentDescription;
    class ESRecordsToProductResolverIndices;
  }  // namespace eventsetup

  class EDConsumerBase {
  public:
    EDConsumerBase();
    virtual ~EDConsumerBase() noexcept(false);

    // disallow copying
    EDConsumerBase(EDConsumerBase const&) = delete;
    EDConsumerBase const& operator=(EDConsumerBase const&) = delete;

    // allow moving
    EDConsumerBase(EDConsumerBase&&) = default;
    EDConsumerBase& operator=(EDConsumerBase&&) = default;

    // ---------- const member functions ---------------------
    ProductResolverIndexAndSkipBit indexFrom(EDGetToken, BranchType, TypeID const&) const;
    ProductResolverIndexAndSkipBit uncheckedIndexFrom(EDGetToken) const;
    /**returns edm::ProductResolverIndexInvalid if type and branch do not match the index
     this can happen if the same InputTag is used for different products */
    ProductResolverIndexAndSkipBit indexFromIfExactMatch(EDGetToken, BranchType, TypeID const&) const;
    EDGetToken getRegisteredToken(TypeID const& typeID,
                                  std::string const& label,
                                  std::string const& instance,
                                  std::string const& processName,
                                  BranchType branchType,
                                  bool skipCurrentProcess) const;

    //used for prefetching
    std::vector<ProductResolverIndexAndSkipBit> const& itemsToGetFrom(TransitionAction iTransition) const {
      return itemsToGetForAction_[static_cast<unsigned int>(iTransition)];
    }
    std::vector<BranchType> const& transitionsToGetFrom(TransitionAction iTransition) const {
      return transitionsToGetForAction_[static_cast<unsigned int>(iTransition)];
    }

    ///\return true if the product corresponding to the index was registered via consumes call
    bool registeredToConsume(ProductResolverIndex, bool, BranchType) const;

    // ---------- static member functions --------------------

    // ---------- member functions ---------------------------
    void updateLookup(BranchType iBranchType, ProductResolverIndexHelper const&);
    void updateLookup(eventsetup::ESRecordsToProductResolverIndices const&);
    void releaseMemoryPostLookupSignal();
    void selectInputProcessBlocks(ProductRegistry const& productRegistry,
                                  ProcessBlockHelperBase const& processBlockHelperBase) {
      doSelectInputProcessBlocks(productRegistry, processBlockHelperBase);
    }

    typedef ProductLabels Labels;
    void labelsForToken(EDGetToken iToken, Labels& oLabels) const;

    /// Convert "@currentProcess" in InputTag process names to the actual current process name.
    void convertCurrentProcessAlias(std::string const& processName);

    std::vector<ModuleConsumesInfo> moduleConsumesInfos() const;
    ///This can only be called before the end of beginJob (after that the underlying data has been deleted)
    /// The pointers held by ModuleConsumesMinimalESInfo will also be invalid at that time so copies of
    /// that class should not be held beyond the end of beginJob.
    std::vector<ModuleConsumesMinimalESInfo> moduleConsumesMinimalESInfos() const;

    ESResolverIndex const* esGetTokenIndices(edm::TransitionAction iTrans) const {
      if (iTrans < edm::TransitionAction::NumberOfEventSetupTransitions) {
        auto const& v = esItemsToGetFromTransition_[static_cast<unsigned int>(iTrans)];
        if (v.empty()) {
          return nullptr;
        }
        return &(esItemsToGetFromTransition_[static_cast<unsigned int>(iTrans)].front());
      }
      return nullptr;
    }

    std::vector<ESResolverIndex> const& esGetTokenIndicesVector(edm::TransitionAction iTrans) const {
      assert(iTrans < edm::TransitionAction::NumberOfEventSetupTransitions);
      return esItemsToGetFromTransition_[static_cast<unsigned int>(iTrans)];
    }

    std::vector<ESRecordIndex> const& esGetTokenRecordIndicesVector(edm::TransitionAction iTrans) const {
      assert(iTrans < edm::TransitionAction::NumberOfEventSetupTransitions);
      return esRecordsToGetFromTransition_[static_cast<unsigned int>(iTrans)];
    }

  protected:
    friend class ConsumesCollector;
    template <TransitionAction TA>
    friend class EDConsumerBaseESAdaptor;
    template <TransitionAction TA>
    friend class EDConsumerBaseWithTagESAdaptor;
    template <TransitionAction TA>
    friend class EDConsumerBaseAdaptor;
    template <typename T, edm::TransitionAction TA, typename TR>
    friend class WillGetIfMatch;
    ///Use a ConsumesCollector to gather consumes information from helper functions
    ConsumesCollector consumesCollector();

    template <typename ProductType, typename TR = gettoken::DefaultTransition>
      requires(not std::is_same_v<TR, BranchType> and (BranchTypeForTransition_v<TR> == InEvent))
    EDGetTokenT<ProductType, TR> consumes(edm::InputTag const& tag) {
      TypeToGet tid = TypeToGet::make<ProductType>();
      return EDGetTokenT<ProductType, TR>{
          recordConsumes(BranchTypeForTransition_v<TR>, TransitionAction::Event, tid, checkIfEmpty(tag)),
          static_cast<unsigned int>(TransitionAction::Event)};
    }

    template <typename ProductType, typename TR, TransitionAction TA>
      requires(not std::is_same_v<TR, BranchType> and BranchTypeForTransition_v<TR> < NumBranchTypes)
    EDGetTokenT<ProductType, TR> consumes(edm::InputTag const& tag) {
      TypeToGet tid = TypeToGet::make<ProductType>();
      return EDGetTokenT<ProductType, TR>{recordConsumes(BranchTypeForTransition_v<TR>, TA, tid, checkIfEmpty(tag)),
                                          static_cast<unsigned int>(TA)};
    }

    template <TransitionAction TA = TransitionAction::Event>
    [[nodiscard]] EDConsumerBaseAdaptor<TA> consumes(edm::InputTag tag) noexcept {
      return EDConsumerBaseAdaptor<TA>(this, std::move(tag));
    }

    template <typename TR = gettoken::DefaultTransition>
      requires(not std::is_same_v<TR, BranchType> and (BranchTypeForTransition_v<TR> == InEvent))
    EDGetToken consumes(const TypeToGet& id, edm::InputTag const& tag) {
      return EDGetToken{recordConsumes(BranchTypeForTransition_v<TR>, TransitionAction::Event, id, checkIfEmpty(tag)),
                        static_cast<unsigned int>(TransitionAction::Event)};
    }

    template <typename TR, TransitionAction TA>
      requires(not std::is_same_v<TR, BranchType> and BranchTypeForTransition_v<TR> < NumBranchTypes)
    EDGetToken consumes(TypeToGet const& id, edm::InputTag const& tag) {
      return EDGetToken{recordConsumes(BranchTypeForTransition_v<TR>, TA, id, checkIfEmpty(tag)),
                        static_cast<unsigned int>(TA)};
    }

    // For consuming event-setup products
    template <typename ESProduct, typename ESRecord, TransitionAction TA = TransitionAction::Event>
    auto esConsumes() {
      return esConsumes<ESProduct, ESRecord, TA>(ESInputTag{});
    }

    template <typename ESProduct, typename ESRecord, TransitionAction TA = TransitionAction::Event>
    auto esConsumes(ESInputTag const& tag) {
      auto [index, productLabel] =
          recordESConsumes(TA,
                           eventsetup::EventSetupRecordKey::makeKey<
                               std::conditional_t<std::is_same_v<ESRecord, edm::DefaultRecord>,
                                                  eventsetup::default_record_t<ESHandleAdapter<ESProduct>>,
                                                  ESRecord>>(),
                           eventsetup::heterocontainer::HCTypeTag::make<ESProduct>(),
                           tag);
      return ESGetToken<ESProduct, ESRecord>{static_cast<unsigned int>(TA), index, productLabel};
    }

    template <TransitionAction TA = TransitionAction::Event>
    [[nodiscard]] constexpr auto esConsumes() {
      return EDConsumerBaseESAdaptor<TA>(this);
    }

    template <TransitionAction TA = TransitionAction::Event>
    [[nodiscard]] auto esConsumes(ESInputTag tag) {
      return EDConsumerBaseWithTagESAdaptor<TA>(this, std::move(tag));
    }

    ///Used with EventSetupRecord::doGet
    template <TransitionAction TA = TransitionAction::Event>
    ESGetTokenGeneric esConsumes(eventsetup::EventSetupRecordKey const& iRecord, eventsetup::DataKey const& iKey) {
      auto [index, productLabel] = recordESConsumes(TA, iRecord, iKey.type(), ESInputTag("", iKey.name().value()));
      return ESGetTokenGeneric(static_cast<unsigned int>(TA), index, iRecord.type());
    }

    /**The passed functor must take the following signature
     *  F( ModuleConsumesInfo const& )
     * The functor will be called for each consumed EDProduct registered for the module
     */
    template <typename F>
    void consumedProducts(F&& iFunc) const;

    /**The passed functor must take the following signature
     * F(edm::ModuleConsumesMinimalESInfo const& )
     * The functor will be called for each consumed ESProduct registered for the module
     */
    template <typename F>
    void consumedESProducts(F&& iFunct) const;

  private:
    void calculateItemsToGet(BranchType);
    virtual void extendUpdateLookup(BranchType iBranchType, ProductResolverIndexHelper const&);
    virtual void registerLateConsumes(eventsetup::ESRecordsToProductResolverIndices const&) {}
    unsigned int recordConsumes(BranchType iBranch,
                                TransitionAction iTransition,
                                TypeToGet const& iType,
                                edm::InputTag const& iTag);
    std::tuple<ESTokenIndex, char const*> recordESConsumes(TransitionAction,
                                                           eventsetup::EventSetupRecordKey const&,
                                                           eventsetup::heterocontainer::HCTypeTag const&,
                                                           edm::ESInputTag const& iTag);

    void throwTypeMismatch(edm::TypeID const&, EDGetToken) const;
    void throwBranchMismatch(BranchType, EDGetToken) const;
    void throwBadToken(edm::TypeID const& iType, EDGetToken iToken) const;
    void throwConsumesCallAfterFrozen(TypeToGet const&, InputTag const&) const;
    void throwESConsumesCallAfterFrozen(eventsetup::EventSetupRecordKey const&,
                                        eventsetup::heterocontainer::HCTypeTag const&,
                                        edm::ESInputTag const&) const;
    void throwESConsumesInProcessBlock() const;

    edm::InputTag const& checkIfEmpty(edm::InputTag const& tag);

    virtual void doSelectInputProcessBlocks(ProductRegistry const&, ProcessBlockHelperBase const&);

    struct ESTokenLookupInfo {
      eventsetup::EventSetupRecordKey m_record;
      eventsetup::DataKey m_key;
      unsigned int m_startOfComponentName;
    };

    enum { kESLookupInfo, kESResolverIndex };

    using ESTokenLookupInfoContainer = edm::SoATuple<ESTokenLookupInfo, ESResolverIndex>;

    ESTokenLookupInfoContainer const& esTokenLookupInfoContainer() const {
      return esDataThatCanBeDeletedEarly_->esTokenLookupInfoContainer_;
    }

    using ESResolverIndexContainer = std::array<std::vector<ESResolverIndex>, kNumberOfEventSetupTransitions>;

    using ConsumesIndexConverter =
        std::vector<std::pair<ESResolverIndexContainer::size_type, std::vector<ESResolverIndex>::size_type>>;

    // This can be used to convert from an index used to access esTokenLookupInfoContainer_
    // into the 2 indexes needed to access esItemsToGetFromTransition_
    ConsumesIndexConverter const& consumesIndexConverter() const {
      return esDataThatCanBeDeletedEarly_->consumesIndexConverter_;
    }

    // ---------- member data --------------------------------

    struct TokenLookupInfo {
      TokenLookupInfo(edm::TypeID const& iID,
                      ProductResolverIndex iIndex,
                      bool skipCurrentProcess,
                      BranchType iBranch,
                      TransitionAction iTransition)
          : m_type(iID), m_index(iIndex, skipCurrentProcess), m_branchType(iBranch), m_transition(iTransition) {}
      edm::TypeID m_type;
      ProductResolverIndexAndSkipBit m_index;
      BranchType m_branchType;
      TransitionAction m_transition;
    };

    struct LabelPlacement {
      LabelPlacement(unsigned int iStartOfModuleLabel,
                     unsigned short iDeltaToProductInstance,
                     unsigned short iDeltaToProcessName)
          : m_startOfModuleLabel(iStartOfModuleLabel),
            m_deltaToProductInstance(iDeltaToProductInstance),
            m_deltaToProcessName(iDeltaToProcessName) {}
      unsigned int m_startOfModuleLabel;
      unsigned short m_deltaToProductInstance;
      unsigned short m_deltaToProcessName;
    };

    //define the purpose of each 'column' in m_tokenInfo
    enum { kLookupInfo, kLabels, kKind };
    edm::SoATuple<TokenLookupInfo, LabelPlacement, edm::KindOfType> m_tokenInfo;

    //m_tokenStartOfLabels holds the entries into this container
    // for each of the 3 labels needed to id the data
    std::vector<char> m_tokenLabels;

    //The arrays are indexed by TransitionAction.
    std::array<std::vector<ProductResolverIndexAndSkipBit>,
               static_cast<size_t>(edm::TransitionAction::NumberOfTransitions)>
        itemsToGetForAction_;
    std::array<std::vector<BranchType>, static_cast<size_t>(edm::TransitionAction::NumberOfTransitions)>
        transitionsToGetForAction_;

    struct ESDataThatCanBeDeletedEarly {
      ESTokenLookupInfoContainer esTokenLookupInfoContainer_;
      ConsumesIndexConverter consumesIndexConverter_;
    };

    std::unique_ptr<ESDataThatCanBeDeletedEarly> esDataThatCanBeDeletedEarly_;

    ESResolverIndexContainer esItemsToGetFromTransition_;

    std::array<std::vector<ESRecordIndex>, kNumberOfEventSetupTransitions> esRecordsToGetFromTransition_;

    bool frozen_;
    bool containsCurrentProcessAlias_;
  };

  template <typename F>
  void EDConsumerBase::consumedProducts(F&& iFunc) const {
    auto itKind = m_tokenInfo.begin<kKind>();
    auto itLabels = m_tokenInfo.begin<kLabels>();
    for (auto itInfo = m_tokenInfo.begin<kLookupInfo>(), itEnd = m_tokenInfo.end<kLookupInfo>(); itInfo != itEnd;
         ++itInfo, ++itKind, ++itLabels) {
      auto labels = *itLabels;
      unsigned int start = labels.m_startOfModuleLabel;
      auto module = &(m_tokenLabels[start]);
      auto productInstance = module + labels.m_deltaToProductInstance;
      auto process = module + labels.m_deltaToProcessName;

      iFunc(ModuleConsumesInfo(itInfo->m_type,
                               module,
                               productInstance,
                               process,
                               itInfo->m_branchType,
                               itInfo->m_transition,
                               *itKind,
                               itInfo->m_index.skipCurrentProcess()));
    }
  }

  template <typename F>
  void EDConsumerBase::consumedESProducts(F&& iFunc) const {
    unsigned int index = 0;
    auto itResolverIndex = esTokenLookupInfoContainer().begin<kESResolverIndex>();
    for (auto it = esTokenLookupInfoContainer().begin<kESLookupInfo>();
         it != esTokenLookupInfoContainer().end<kESLookupInfo>();
         ++it, ++index, ++itResolverIndex) {
      //NOTE: memory for it->m_key is passed on to call via the ModuleConsumesMinimalESInfo constructor
      // this avoids a copy and avoids code later in the call chain accidently using deleted memory
      iFunc(ModuleConsumesMinimalESInfo(static_cast<TransitionAction>(consumesIndexConverter()[index].first),
                                        it->m_record,
                                        it->m_key,
                                        &(m_tokenLabels[it->m_startOfComponentName]),
                                        *itResolverIndex));
    }
  }

  template <TransitionAction TR>
  class EDConsumerBaseESAdaptor {
  public:
    template <typename TYPE, typename REC>
    ESGetToken<TYPE, REC> consumes() {
      return m_consumer->template esConsumes<TYPE, REC, TR>();
    }

  private:
    //only EDConsumerBase is allowed to make an instance of this class
    friend class EDConsumerBase;
    EDConsumerBaseESAdaptor(EDConsumerBase* iBase) : m_consumer(iBase) {}

    EDConsumerBase* m_consumer;
  };

  template <TransitionAction TR>
  class EDConsumerBaseWithTagESAdaptor {
  public:
    template <typename TYPE, typename REC>
    ESGetToken<TYPE, REC> consumes() {
      return m_consumer->template esConsumes<TYPE, REC, TR>(m_tag);
    }

  private:
    //only EDConsumerBase is allowed to make an instance of this class
    friend class EDConsumerBase;
    EDConsumerBaseWithTagESAdaptor(EDConsumerBase* iBase, ESInputTag iTag) noexcept
        : m_consumer(iBase), m_tag(std::move(iTag)) {}

    EDConsumerBase* m_consumer;
    ESInputTag const m_tag;
  };

  template <TransitionAction TA>
  class EDConsumerBaseAdaptor {
  public:
    template <typename TYPE, typename TR>
    EDGetTokenT<TYPE, TR> consumes() {
      return m_consumer->template consumes<TYPE, TR, TA>(m_tag);
    }

  private:
    //only EDConsumerBase is allowed to make an instance of this class
    friend class EDConsumerBase;
    EDConsumerBaseAdaptor(EDConsumerBase* iBase, edm::InputTag iTag) noexcept
        : m_consumer(iBase), m_tag(std::move(iTag)) {}

    EDConsumerBase* m_consumer;
    edm::InputTag const m_tag;
  };

}  // namespace edm

#endif
