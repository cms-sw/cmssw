//Test of l1t::AlkaidModel with a small dummy alkaid model
// Tests model loading (incl. two instances of the same model), exact outputs (batched and one at a time) and errors on bad input.
//
// dummy model datafile : test/data/alkaid_test_model.json:
//  made with alkaid 0.8.2 (Python) by make_alkaid_test_model.py
//  x = quantize(FVArrayInput((2,)), 1, 3, 2)          # inputs truncated to steps of 0.25
//  y = relu(x @ [[1, 1], [2, -1]] + [0.5, 0])         # y0 = relu(x0 + 2*x1 + 0.5), y1 = relu(x0 - x1)
//  trace(inp, y).save("alkaid_test_model.json")

#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "L1Trigger/L1TML/interface/AlkaidModel.h"

#include "cppunit/extensions/HelperMacros.h"
#include <string>
#include <vector>
#include "Utilities/Testing/interface/CppUnit_testdriver.icpp"

namespace {
  const std::string kModel = "L1Trigger/L1TML/test/data/alkaid_test_model.json";
  const std::vector<double> kInputs = {1, 2, 3, -1, 0.3, 0.6, -2, 1, 7.75, 7.75};
  const std::vector<double> kOutputs = {5.5, 0, 1.5, 4, 1.75, 0, 0.5, 0, 23.75, 0};
}  // namespace

class test_AlkaidModel : public CppUnit::TestFixture {
  CPPUNIT_TEST_SUITE(test_AlkaidModel);
  CPPUNIT_TEST(doModelLoad);
  CPPUNIT_TEST(doMultiModelLoad);
  CPPUNIT_TEST(doEvaluate);
  CPPUNIT_TEST(doBadInput);
  CPPUNIT_TEST_SUITE_END();

public:
  void doModelLoad();
  void doMultiModelLoad();
  void doEvaluate();
  void doBadInput();
};

CPPUNIT_TEST_SUITE_REGISTRATION(test_AlkaidModel);

void test_AlkaidModel::doModelLoad() {
  const l1t::AlkaidModel model(edm::FileInPath(kModel).fullPath(), 2, 2);
  CPPUNIT_ASSERT_EQUAL(size_t(2), model.nInputs());
  CPPUNIT_ASSERT_EQUAL(size_t(2), model.nOutputs());
}

void test_AlkaidModel::doMultiModelLoad() {
  const l1t::AlkaidModel model_a(edm::FileInPath(kModel).fullPath(), 2, 2);
  const l1t::AlkaidModel model_b(edm::FileInPath(kModel).fullPath(), 2, 2);
  l1t::AlkaidModel::Scratch scratch;
  std::vector<double> out_a(2), out_b(2);
  model_a.evaluate(std::vector<double>{1, 2}, out_a, scratch);
  model_b.evaluate(std::vector<double>{1, 2}, out_b, scratch);
  CPPUNIT_ASSERT(out_a == out_b);
}

void test_AlkaidModel::doEvaluate() {
  const l1t::AlkaidModel model(edm::FileInPath(kModel).fullPath(), 2, 2);
  l1t::AlkaidModel::Scratch scratch;

  // the 5 samples twice: 10 samples = one batch of 8 + 2 single, so both loops of evaluate() run
  std::vector<double> inputs(kInputs), expected(kOutputs);
  inputs.insert(inputs.end(), kInputs.begin(), kInputs.end());
  expected.insert(expected.end(), kOutputs.begin(), kOutputs.end());

  std::vector<double> outputs(expected.size());
  model.evaluate(inputs, outputs, scratch);
  CPPUNIT_ASSERT(outputs == expected);  // exact: all values are multiples of 0.25
}

void test_AlkaidModel::doBadInput() {
  CPPUNIT_ASSERT_THROW(l1t::AlkaidModel("/nonexistent/model.json", 2, 2), cms::Exception);
  // the model has 2 inputs and 2 outputs, the caller expects 3 outputs
  CPPUNIT_ASSERT_THROW(l1t::AlkaidModel(edm::FileInPath(kModel).fullPath(), 2, 3), cms::Exception);

  const l1t::AlkaidModel model(edm::FileInPath(kModel).fullPath(), 2, 2);
  l1t::AlkaidModel::Scratch scratch;
  std::vector<double> outputs(2), tooManyOutputs(4);
  // 3 inputs: not a whole number of samples
  CPPUNIT_ASSERT_THROW(model.evaluate(std::vector<double>(3), outputs, scratch), cms::Exception);
  // 1 sample of inputs, 2 samples of outputs
  CPPUNIT_ASSERT_THROW(model.evaluate(std::vector<double>(2), tooManyOutputs, scratch), cms::Exception);
}
