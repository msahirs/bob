#pragma once

#include "nanobind/nanobind.h"
#include "nanobind/stl/unique_ptr.h"

namespace hagelslag {

void registerStepRecordBindings(nanobind::module_ &module);

} // namespace hagelslag
