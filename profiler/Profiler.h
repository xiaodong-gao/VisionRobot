#pragma once

// Headers come from tracy-0.15.0/public. Release compiles public/TracyClient.cpp
// with TRACY_ENABLE. The installed TracyClient.lib was built with profiling off,
// so its symbols do not match. Zones are empty unless TRACY_ENABLE is set.
#include <tracy/Tracy.hpp>
