#pragma once

// The one header of the kernels built as host + device modules by kernel/utils.py load_jit (this fork's HIP kernels):
// the launch helpers and the device helpers that the runtime-compiled kernels (kernel/jit.py) include separately.
#include <freetoken/launch.h>

#include <freetoken/device.cuh>
