#pragma once

namespace hagelslag {

class StepRecord {
public:
  virtual ~StepRecord() = default;
  StepRecord(const StepRecord &) = delete;
  StepRecord &operator=(const StepRecord &) = delete;

protected:
  StepRecord() = default;
};

} // namespace hagelslag
