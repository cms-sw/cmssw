#ifndef FWCore_Reflection_test_TestObjectsWithoutDictionary_h
#define FWCore_Reflection_test_TestObjectsWithoutDictionary_h

#include <vector>

namespace edmtest::reflection {
  class IntObjectWithoutDictionary {
  public:
    IntObjectWithoutDictionary();
    IntObjectWithoutDictionary(int v) : value_(v) {}

    int get() const { return value_; }

  private:
    int value_ = 0;
  };

  // Has a dictionary, but the class of its data member does not
  class ObjectWithMemberWithoutDictionary {
  public:
    ObjectWithMemberWithoutDictionary();
    ObjectWithMemberWithoutDictionary(int v) : member_{v} {}

    int get() const { return member_.front().get(); }

  private:
    std::vector<IntObjectWithoutDictionary> member_;
  };

  // The dictionary exists only for the instantiation with int. The
  // class template is still known to ROOT, so requesting any other
  // instantiation triggers auto-parsing of the header.
  template <typename T>
  class TemplatedObject {
  public:
    TemplatedObject() = default;
    TemplatedObject(T v) : value_(v) {}

    T get() const { return value_; }

  private:
    T value_ = T();
  };
}  // namespace edmtest::reflection

#endif
