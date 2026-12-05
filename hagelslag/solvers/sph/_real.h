#pragma once

namespace hagelslag {

#ifdef USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

} // namespace hagelslag
