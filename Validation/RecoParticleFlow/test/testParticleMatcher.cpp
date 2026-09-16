#include <cppunit/extensions/HelperMacros.h>

#include "Validation/RecoParticleFlow/interface/ParticleMatcher.h"

namespace {
  class MockParticle {
  public:
    MockParticle(float eta, float phi) : eta_(eta), phi_(phi) {}
    float eta() const { return eta_; }
    float phi() const { return phi_; }

  private:
    float eta_, phi_;
  };
}  // namespace

class testParticleMatcher : public CppUnit::TestFixture {
  CPPUNIT_TEST_SUITE(testParticleMatcher);
  CPPUNIT_TEST(testEmptyCollections);
  CPPUNIT_TEST(testSimpleOneToOne);
  CPPUNIT_TEST(testDRCutExcludesFarPairs);
  CPPUNIT_TEST(testGloballyClosestFirstNotArrayOrderGreedy);
  CPPUNIT_TEST_SUITE_END();

public:
  void setUp() {}
  void tearDown() {}

  void testEmptyCollections();
  void testSimpleOneToOne();
  void testDRCutExcludesFarPairs();
  void testGloballyClosestFirstNotArrayOrderGreedy();
};

void testParticleMatcher::testEmptyCollections() {
  std::vector<MockParticle> refs;
  std::vector<MockParticle> targets;
  auto result = pfvalidation::exclusiveMatch(refs, targets, 0.15f);
  CPPUNIT_ASSERT(result.refToTarget.empty());
  CPPUNIT_ASSERT(result.targetToRef.empty());
}

void testParticleMatcher::testSimpleOneToOne() {
  std::vector<MockParticle> refs = {MockParticle(0.0f, 0.0f)};
  std::vector<MockParticle> targets = {MockParticle(0.01f, 0.0f)};
  auto result = pfvalidation::exclusiveMatch(refs, targets, 0.15f);
  CPPUNIT_ASSERT_EQUAL(0, result.refToTarget[0]);
  CPPUNIT_ASSERT_EQUAL(0, result.targetToRef[0]);
}

void testParticleMatcher::testDRCutExcludesFarPairs() {
  std::vector<MockParticle> refs = {MockParticle(0.0f, 0.0f)};
  std::vector<MockParticle> targets = {MockParticle(1.0f, 0.0f)};
  auto result = pfvalidation::exclusiveMatch(refs, targets, 0.15f);
  CPPUNIT_ASSERT_EQUAL(-1, result.refToTarget[0]);
  CPPUNIT_ASSERT_EQUAL(-1, result.targetToRef[0]);
}

// The closest pair B-X must win even though A appears first.
void testParticleMatcher::testGloballyClosestFirstNotArrayOrderGreedy() {
  std::vector<MockParticle> refs = {
      MockParticle(0.02f, 0.0f),  // A
      MockParticle(0.01f, 0.0f),  // B
  };
  std::vector<MockParticle> targets = {
      MockParticle(0.0f, 0.0f),   // X
      MockParticle(-0.03f, 0.0f)  // Y
  };

  auto result = pfvalidation::exclusiveMatch(refs, targets, 1.0f);

  // A -> Y (index 1), B -> X (index 0)
  CPPUNIT_ASSERT_EQUAL(1, result.refToTarget[0]);
  CPPUNIT_ASSERT_EQUAL(0, result.refToTarget[1]);
  CPPUNIT_ASSERT_EQUAL(1, result.targetToRef[0]);
  CPPUNIT_ASSERT_EQUAL(0, result.targetToRef[1]);
}

CPPUNIT_TEST_SUITE_REGISTRATION(testParticleMatcher);
