#include "vulkan.h"

#include <inferbridge/native_harness_vulkan_implementation.h>

namespace depth_pro_native {
namespace {

constexpr VulkanContextTraits vulkan_context_traits{
    "DPRO_VULKAN_PROFILE",
    false,
#if defined(_WIN32)
    true,
#else
    false,
#endif
};

}  // namespace

#include <inferbridge/vulkan/context/vulkan_implementation.h>

}  // namespace depth_pro_native
