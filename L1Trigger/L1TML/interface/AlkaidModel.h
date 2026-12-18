#ifndef L1Trigger_L1TML_AlkaidModel_h
#define L1Trigger_L1TML_AlkaidModel_h

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace l1t {

  // Model object for L1T NN emulation stored in alkaid ALIR format (*.json or *.json.gz)
  // Read-only after loading: one instance can be shared by all streams
  class AlkaidModel {
  public:
    struct Scratch {
      std::vector<int64_t> buffer;
    };

    AlkaidModel(const std::string& fullPath, size_t nInputs, size_t nOutputs);
    ~AlkaidModel();

    AlkaidModel(const AlkaidModel&) = delete;
    AlkaidModel& operator=(const AlkaidModel&) = delete;
    AlkaidModel(AlkaidModel&&) = delete;
    AlkaidModel& operator=(AlkaidModel&&) = delete;

    size_t nInputs() const { return nInputs_; }
    size_t nOutputs() const { return nOutputs_; }
    const std::string& path() const { return path_; }

    void evaluate(std::span<const double> inputs, std::span<double> outputs, Scratch& scratch) const;

    static constexpr size_t kBatchSize = 8;

  private:
    struct Impl;
    static std::unique_ptr<const Impl> load(const std::string& fullPath);

    const std::string path_;
    const std::unique_ptr<const Impl> impl_;
    const size_t nInputs_;
    const size_t nOutputs_;
    const size_t nSlots_;
  };

}  // namespace l1t

#endif
