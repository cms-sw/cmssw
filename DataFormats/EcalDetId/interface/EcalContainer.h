#ifndef ECALDETID_ECALCONTAINER_H
#define ECALDETID_ECALCONTAINER_H

#include "DataFormats/DetId/interface/DetId.h"
#include "FWCore/Utilities/interface/Exception.h"
#include <vector>
#include <utility>
#include <algorithm>

/* a generic container for ecal items
 * provides access by hashedIndex and by DetId...
 */

template <typename DetId, typename T>
class EcalContainer {
public:
  typedef EcalContainer<DetId, T> self;
  typedef T Item;
  typedef Item value_type;
  typedef typename std::vector<Item> Items;
  typedef typename std::vector<Item>::const_iterator const_iterator;
  typedef typename std::vector<Item>::iterator iterator;

  EcalContainer() { checkAndResize(); }

  void clear() {
    m_items.clear();
    checkAndResize();
  }

  void insert(std::pair<uint32_t, Item> const& a) { (*this)[a.first] = a.second; }

  inline const Item& item(size_t hashid) const { return m_items[hashid]; }

  inline const Items& items() const { return m_items; }

  inline Item& operator[](uint32_t rawId) {
    checkAndResize();
    DetId id(rawId);
    if (!isValidId(id))
      throw cms::Exception("InvalidDetId")
          << "EcalContainer::operator[]: DetId 0x" << std::hex << rawId << " is not an ECAL DetId";
    return m_items[id.hashedIndex()];
  }

  void checkAndResize() {
    if (m_items.empty()) {
      m_items.resize(DetId::kSizeForDenseIndexing);
    }
  }

  void checkAndResize(size_t priv_size) {
    // this method allows to resize the vector to a specific size forcing a specific value
    if (m_items.empty()) {
      m_items.resize(priv_size);
    }
  }

  inline Item const& operator[](uint32_t rawId) const {
    DetId id(rawId);
    if (!isValidId(id))
      return dummy_item();
    return m_items[id.hashedIndex()];
  }

  inline const_iterator find(uint32_t rawId) const {
    DetId ib(rawId);
    if (!isValidId(ib))
      return m_items.end();
    return m_items.begin() + ib.hashedIndex();
  }

  inline const_iterator begin() const { return m_items.begin(); }

  inline const_iterator end() const { return m_items.end(); }

  inline size_t size() const { return m_items.size(); }

  void setItems(const std::vector<Item>& items) { m_items = items; }

private:
  static const Item& dummy_item() {
    static const Item s_dummy{};
    return s_dummy;
  }

  // not protected on EB <--> EE swap -- FIXME?
  inline bool isValidId(const DetId id) const { return id.det() == ::DetId::Ecal; };

  std::vector<Item> m_items;
};

#endif  // ECALCONTAINER
