#include "L1Trigger/L1TML/interface/AlkaidModel.h"

#include <exception>

#include "alkaid/alir/ALIRInterpreter.hh"
#include "FWCore/Utilities/interface/Exception.h"

// Alkaid interpreter for L1T NN emulation from models stored as JSON files
struct l1t::AlkaidModel::Impl {
  alir::ALIRInterpreter interpreter;
};

// Constructor: requires json file path, nInputs, and nOutputs matching NN model
l1t::AlkaidModel::AlkaidModel(const std::string& fullPath, size_t nInputs, size_t nOutputs)
    : path_(fullPath),
      impl_(load(fullPath)),
      nInputs_(impl_->interpreter.get_n_in()),
      nOutputs_(impl_->interpreter.get_n_out()),
      nSlots_(impl_->interpreter.get_n_slots()) {
  // the model must have the shape the caller fills and reads
  if (nInputs_ != nInputs || nOutputs_ != nOutputs || nInputs_ == 0 || nOutputs_ == 0)
    throw cms::Exception("AlkaidModel") << "alkaid model " << fullPath << " has " << nInputs_ << " inputs and "
                                        << nOutputs_ << " outputs, the caller needs " << nInputs << " and " << nOutputs
                                        << " (both > 0)";
}

l1t::AlkaidModel::~AlkaidModel() = default;

// Wrapper for ALIR interpreter exec_batch(const double* inputs, double* outputs) API
void l1t::AlkaidModel::evaluate(std::span<const double> inputs, std::span<double> outputs, Scratch& scratch) const {
  const size_t nSamples = inputs.size() / nInputs_;
  // inputs and outputs must hold the same number of whole samples
  if (inputs.size() != nSamples * nInputs_ || outputs.size() != nSamples * nOutputs_)
    throw cms::Exception("AlkaidModel") << "evaluate (" << path_ << "): got " << inputs.size() << " inputs and "
                                        << outputs.size() << " outputs, expected a multiple of " << nInputs_
                                        << " inputs and " << nOutputs_ << " outputs per sample, for the same number "
                                        << "of samples";

  if (scratch.buffer.size() < nSlots_ * kBatchSize)
    scratch.buffer.resize(nSlots_ * kBatchSize);

  const alir::ALIRInterpreter& interpreter = impl_->interpreter;
  size_t sample = 0;

  // run over full batches of kBatchSize samples at once
  while (sample + kBatchSize <= nSamples) {
    interpreter.exec_batch<static_cast<int>(kBatchSize)>(
        &inputs[sample * nInputs_], &outputs[sample * nOutputs_], kBatchSize, scratch.buffer.data());
    sample += kBatchSize;
  }

  // any leftover partial batches evaluated one sample at a time
  while (sample < nSamples) {
    interpreter.exec_batch<1>(&inputs[sample * nInputs_], &outputs[sample * nOutputs_], 1, scratch.buffer.data());
    ++sample;
  }
}

// Load model from json datafile
std::unique_ptr<const l1t::AlkaidModel::Impl> l1t::AlkaidModel::load(const std::string& fullPath) {
  auto impl = std::make_unique<Impl>();
  try {
    impl->interpreter.load_from_json_file(fullPath);
  } catch (const std::exception& e) {
    // cms::Exception for missing or corrupt file, unsupported ALIR version
    throw cms::Exception("AlkaidModel") << "cannot load alkaid model " << fullPath << ": " << e.what();
  }
  return impl;
}
