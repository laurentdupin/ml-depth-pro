#include "operators.h"

#include "inferbridge/native_harness_environment.h"

#include <inferbridge/vulkan/operators/convolution_shaders.h>
#include <inferbridge/vulkan/operators/attention_shaders.h>
#include <inferbridge/vulkan/operators/linear_shaders.h>
#include "add_scaled_spv.h"
#include "add_spv.h"
#include "add_position_spv.h"
#include "bilinear_align_true_spv.h"
#include "bilinear_align_true_image_spv.h"
#include "gelu_spv.h"
#include "layer_norm_spv.h"
#include "layer_norm_parallel_spv.h"
#include "linear_spv.h"
#include "linear16_spv.h"
#include "linear_vec4_spv.h"
#include "linear_vec8_spv.h"
#include "linear_vec16_spv.h"
#include "inferbridge/native_harness_precision.h"
#include "prepare_tokens_spv.h"
#include "position_bicubic_spv.h"
#include "project_tokens_spv.h"
#include "project_tokens_half_spv.h"
#include "relu_spv.h"
#include "add_batch_position_spv.h"
#include "tokens_to_nchw_spv.h"
#include "merge_patch_spv.h"
#include "concatenate_spv.h"
#include "bilinear_half_pixel_spv.h"
#include "scale_inverse_spv.h"
#include "reciprocal_depth_spv.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace depth_pro_native {
#include <inferbridge/vulkan/operators/patch_embedding.h>
namespace {

std::uint32_t divide_up(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}

void require_bytes(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float) ||
        buffer.size() < elements * sizeof(float)) {
        throw std::invalid_argument(
            std::string(name) + " Vulkan buffer is too small");
    }
}

void require_half_elements(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    const std::uint64_t words = (elements + 1) / 2;
    if (words > std::numeric_limits<std::uint64_t>::max() /
            sizeof(std::uint32_t) ||
        buffer.size() < words * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            std::string(name) + " packed-half Vulkan buffer is too small");
    }
}

}  // namespace

VulkanOperators::VulkanOperators(
    VulkanContext& context, bool half_arithmetic)
    : context_(context),
      convolution_(context, INFERBRIDGE_CONVOLUTION_SHADERS(dpro),
          half_arithmetic),
      linear_kernels_(context, INFERBRIDGE_LINEAR_SHADERS(dpro),
          half_arithmetic),
      attention_kernels_(context, INFERBRIDGE_ATTENTION_SHADERS(dpro)),
      linear_(context.create_pipeline(
          dpro_linear_spv, dpro_linear_spv_size, 4, 12)),
      linear16_(context.create_pipeline(
          dpro_linear16_spv, dpro_linear16_spv_size, 4, 12)),
      linear_vec4_(context.create_pipeline(
          dpro_linear_vec4_spv,
          dpro_linear_vec4_spv_size, 4, 12)),
      linear_vec8_(context.create_pipeline(
          dpro_linear_vec8_spv,
          dpro_linear_vec8_spv_size, 4, 12)),
      linear_vec16_(context.create_pipeline(
          dpro_linear_vec16_spv,
          dpro_linear_vec16_spv_size, 4, 12)),
      gelu_(context.create_pipeline(
          dpro_gelu_spv, dpro_gelu_spv_size, 2, 8)),
      layer_norm_(context.create_pipeline(
          dpro_layer_norm_spv, dpro_layer_norm_spv_size, 4, 12)),
      layer_norm_parallel_(context.create_pipeline(
          dpro_layer_norm_parallel_spv,
          dpro_layer_norm_parallel_spv_size, 4, 12)),
      add_scaled_(context.create_pipeline(
          dpro_add_scaled_spv, dpro_add_scaled_spv_size, 4, 12)),
      prepare_tokens_(context.create_pipeline(
          dpro_prepare_tokens_spv,
          dpro_prepare_tokens_spv_size,
          2,
          sizeof(PatchRowsParameters))),
      position_bicubic_(context.create_pipeline(
          dpro_position_bicubic_spv,
          dpro_position_bicubic_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          },
          0)),
      add_position_(context.create_pipeline(
          dpro_add_position_spv,
          dpro_add_position_spv_size,
          4,
          20)),
      add_(context.create_pipeline(
          dpro_add_spv, dpro_add_spv_size, 3, 4)),
      project_tokens_(context.create_pipeline(
          dpro_project_tokens_spv,
          dpro_project_tokens_spv_size,
          4,
          20)),
      project_tokens_half_(context.create_pipeline(
          dpro_project_tokens_half_spv,
          dpro_project_tokens_half_spv_size,
          4,
          20)),
      bilinear_align_true_(context.create_pipeline(
          dpro_bilinear_align_true_spv,
          dpro_bilinear_align_true_spv_size,
          2,
          24)),
      bilinear_align_true_image_(context.create_pipeline(
          dpro_bilinear_align_true_image_spv,
          dpro_bilinear_align_true_image_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          },
          16)),
      relu_(context.create_pipeline(
          dpro_relu_spv, dpro_relu_spv_size, 2, 4)),
      add_batch_position_(context.create_pipeline(
          dpro_add_batch_position_spv,
          dpro_add_batch_position_spv_size, 2, 8)),
      tokens_to_nchw_(context.create_pipeline(
          dpro_tokens_to_nchw_spv,
          dpro_tokens_to_nchw_spv_size, 2, 8)),
      merge_patch_(context.create_pipeline(
          dpro_merge_patch_spv,
          dpro_merge_patch_spv_size, 2, 16)),
      concatenate_(context.create_pipeline(
          dpro_concatenate_spv,
          dpro_concatenate_spv_size, 3, 8)),
      bilinear_half_pixel_(context.create_pipeline(
          dpro_bilinear_half_pixel_spv,
          dpro_bilinear_half_pixel_spv_size, 2, 20)),
      scale_inverse_(context.create_pipeline(
          dpro_scale_inverse_spv,
          dpro_scale_inverse_spv_size, 3, 4)),
      reciprocal_depth_(context.create_pipeline(
          dpro_reciprocal_depth_spv,
          dpro_reciprocal_depth_spv_size, 2, 4)) {
    linear_.set_debug_name("linear");
    linear16_.set_debug_name("linear16");
    linear_vec4_.set_debug_name("linear_vec4");
    linear_vec8_.set_debug_name("linear_vec8");
    linear_vec16_.set_debug_name("linear_vec16");
    if (context.supports_float16()) {
    }
    gelu_.set_debug_name("gelu");
    layer_norm_.set_debug_name("layer_norm");
    layer_norm_parallel_.set_debug_name("layer_norm_parallel");
    add_scaled_.set_debug_name("add_scaled");
    prepare_tokens_.set_debug_name("prepare_tokens");
    position_bicubic_.set_debug_name("position_bicubic");
    add_position_.set_debug_name("add_position");
    add_.set_debug_name("add");
    project_tokens_.set_debug_name("project_tokens");
    project_tokens_half_.set_debug_name(
        "project_tokens_half");
    bilinear_align_true_.set_debug_name(
        "bilinear_align_true");
    bilinear_align_true_image_.set_debug_name(
        "bilinear_align_true_image");
    relu_.set_debug_name("relu");
    add_batch_position_.set_debug_name("add_batch_position");
    tokens_to_nchw_.set_debug_name("tokens_to_nchw");
    merge_patch_.set_debug_name("merge_patch");
    concatenate_.set_debug_name("concatenate");
    bilinear_half_pixel_.set_debug_name("bilinear_half_pixel");
    scale_inverse_.set_debug_name("scale_inverse");
    reciprocal_depth_.set_debug_name("reciprocal_depth");
}

void VulkanOperators::prepare_tokens16(
    VulkanBuffer& output,
    const VulkanBuffer& image,
    const VulkanBuffer& patch_weight,
    const VulkanBuffer& patch_bias,
    const VulkanBuffer& class_token,
    const VulkanBuffer& position,
    std::uint32_t batches) {
    if (batches == 0) {
        throw std::invalid_argument("token batch cannot be zero");
    }
    require_bytes(
        image, std::uint64_t(batches) * 3 * 384 * 384, "image");
    require_bytes(
        patch_weight, std::uint64_t(1024) * 3 * 16 * 16,
        "patch weight");
    require_bytes(patch_bias, 1024, "patch bias");
    require_bytes(class_token, 1024, "class token");
    require_bytes(position, std::uint64_t(577) * 1024, "position");
    require_bytes(
        output, std::uint64_t(batches) * 577 * 1024, "tokens");
    embed_patches(
        context_, prepare_tokens_, output, image, class_token, 384, 384, 16,
        1024, batches,
        [&](VulkanBuffer& result, const VulkanBuffer& rows,
            std::uint32_t count, std::uint32_t columns) {
            multiply_wide(
                *this, result, rows, patch_weight, patch_bias, count, columns,
                1024, 0);
        });
    const std::uint32_t parameters[2] = {577u * 1024u, batches};
    context_.dispatch(
        add_batch_position_, {&output, &position},
        parameters, sizeof(parameters),
        divide_up(577u * 1024u, 256), batches);
}

void VulkanOperators::tokens_to_nchw(
    VulkanBuffer& output,
    const VulkanBuffer& tokens,
    std::uint32_t channels,
    std::uint32_t batch_index) {
    require_bytes(
        tokens,
        std::uint64_t(batch_index + 1) * 577 * channels,
        "tokens");
    require_bytes(output, std::uint64_t(576) * channels, "image");
    const std::uint32_t parameters[2] = {
        channels, batch_index};
    context_.dispatch(
        tokens_to_nchw_, {&output, &tokens},
        parameters, sizeof(parameters),
        divide_up(channels * 576, 256));
}

void VulkanOperators::merge_patch(
    VulkanBuffer& output,
    const VulkanBuffer& patch,
    std::uint32_t channels,
    std::uint32_t steps,
    std::uint32_t padding,
    std::uint32_t patch_index) {
    if (steps == 0 || padding >= 12 ||
        patch_index >= steps * steps) {
        throw std::invalid_argument("invalid patch merge dimensions");
    }
    const std::uint32_t side =
        24 + (steps - 1) * (24 - 2 * padding);
    require_bytes(patch, std::uint64_t(channels) * 576, "patch");
    require_bytes(
        output, std::uint64_t(channels) * side * side, "merge output");
    struct Parameters {
        std::uint32_t channels;
        std::uint32_t steps;
        std::uint32_t padding;
        std::uint32_t patch_index;
    } parameters{channels, steps, padding, patch_index};
    context_.dispatch(
        merge_patch_, {&output, &patch},
        &parameters, sizeof(parameters), 3, 3, channels);
}

void VulkanOperators::concatenate(
    VulkanBuffer& output,
    const VulkanBuffer& first,
    const VulkanBuffer& second,
    std::uint32_t first_count,
    std::uint32_t second_count) {
    require_bytes(first, first_count, "first concat input");
    require_bytes(second, second_count, "second concat input");
    require_bytes(
        output, std::uint64_t(first_count) + second_count,
        "concat output");
    const std::uint32_t parameters[2] = {
        first_count, second_count};
    context_.dispatch(
        concatenate_, {&output, &first, &second},
        parameters, sizeof(parameters),
        divide_up(first_count + second_count, 256));
}

void VulkanOperators::bilinear_half_pixel(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    std::uint32_t input_width,
    std::uint32_t input_height,
    std::uint32_t output_width,
    std::uint32_t output_height,
    std::uint32_t channels) {
    require_bytes(
        input, std::uint64_t(input_width) * input_height * channels,
        "resize input");
    require_bytes(
        output, std::uint64_t(output_width) * output_height * channels,
        "resize output");
    const std::uint32_t parameters[5] = {
        input_width, input_height, output_width, output_height, channels};
    context_.dispatch(
        bilinear_half_pixel_, {&output, &input},
        parameters, sizeof(parameters),
        divide_up(output_width, 8), divide_up(output_height, 8), channels);
}

void VulkanOperators::scale_inverse(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    const VulkanBuffer& fov,
    std::uint32_t count) {
    require_bytes(input, count, "inverse input");
    require_bytes(output, count, "inverse output");
    require_bytes(fov, 1, "fov");
    context_.dispatch(
        scale_inverse_, {&output, &input, &fov},
        &count, sizeof(count), divide_up(count, 256));
}

void VulkanOperators::reciprocal_depth(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    std::uint32_t count) {
    require_bytes(input, count, "inverse input");
    require_bytes(output, count, "depth output");
    context_.dispatch(
        reciprocal_depth_, {&output, &input},
        &count, sizeof(count), divide_up(count, 256));
}

#include <inferbridge/vulkan/operators/vulkan_operators_linear_int8.h>

void VulkanOperators::linear(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    const VulkanBuffer& weight,
    const VulkanBuffer& bias,
    std::uint32_t rows,
    std::uint32_t input_columns,
    std::uint32_t output_columns,
    bool gelu,
    bool block16,
    bool half_weight,
    bool vectorized,
    std::uint32_t vector_tile) {
    if (rows == 0 || input_columns == 0 || output_columns == 0) {
        throw std::invalid_argument("linear dimensions cannot be zero");
    }
    require_bytes(input, std::uint64_t(rows) * input_columns, "input");
    const std::uint64_t weight_elements =
        std::uint64_t(output_columns) * input_columns;
    if (half_weight) {
        require_half_elements(weight, weight_elements, "weight");
    } else {
        require_bytes(weight, weight_elements, "weight");
    }
    require_bytes(bias, output_columns, "bias");
    require_bytes(
        output, std::uint64_t(rows) * output_columns, "output");
    if (half_weight) {
        linear_kernels_.multiply_half(
            output, input, weight, bias, rows, input_columns, output_columns,
            gelu);
        return;
    }
    struct Parameters {
        std::uint32_t rows;
        std::uint32_t input_columns;
        std::uint32_t output_columns;
    } parameters{rows, input_columns, output_columns};
    VulkanPipeline& pipeline = vectorized
        ? (vector_tile == 16
            ? linear_vec16_
            : (vector_tile == 8
                ? linear_vec8_
                : linear_vec4_))
        : (block16 ? linear16_ : linear_);
    context_.dispatch(
        pipeline,
        {&output, &input, &weight, &bias},
        &parameters,
        sizeof(parameters),
        vectorized
            ? divide_up(divide_up(output_columns, 4), 16)
            : divide_up(divide_up(output_columns, 4), 8),
        vectorized
            ? divide_up(rows, 56)
            : divide_up(divide_up(rows, 4), 8));
    if (gelu) {
        struct GeluParameters {
            std::uint32_t count;
            std::uint32_t offset;
        };
        constexpr std::uint32_t maximum_elements =
            65535u * 256u;
        const std::uint32_t count = rows * output_columns;
        for (std::uint32_t offset = 0;
             offset < count;
             offset += maximum_elements) {
            const GeluParameters gelu_parameters{
                std::min(maximum_elements, count - offset),
                offset};
            context_.dispatch(
                gelu_,
                {&output, &output},
                &gelu_parameters,
                sizeof(gelu_parameters),
                divide_up(gelu_parameters.count, 256));
        }
    }
}

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_variant_2.h>

void VulkanOperators::add_scaled(
    VulkanBuffer& output,
    const VulkanBuffer& residual,
    const VulkanBuffer& addend,
    const VulkanBuffer& scale,
    std::uint32_t count,
    std::uint32_t columns) {
    if (count == 0 || columns == 0 || count % columns != 0) {
        throw std::invalid_argument("invalid add-scaled dimensions");
    }
    require_bytes(output, count, "output");
    require_bytes(residual, count, "residual");
    require_bytes(addend, count, "addend");
    require_bytes(scale, columns, "scale");
    struct Parameters {
        std::uint32_t count;
        std::uint32_t columns;
        std::uint32_t offset;
    };
    constexpr std::uint32_t maximum_elements =
        65535u * 256u;
    for (std::uint32_t offset = 0;
         offset < count;
         offset += maximum_elements) {
        const Parameters parameters{
            std::min(maximum_elements, count - offset),
            columns,
            offset};
        context_.dispatch(
            add_scaled_,
            {&output, &addend, &scale, &residual},
            &parameters,
            sizeof(parameters),
            divide_up(parameters.count, 256));
    }
}

#include <inferbridge/vulkan/operators/vulkan_operators_attention_head64.h>

#include <inferbridge/vulkan/operators/vulkan_operators_prepare_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_project_tokens_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv_transpose_nonoverlap.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_image.h>

#include <inferbridge/vulkan/operators/vulkan_operators_relu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add.h>

}  // namespace depth_pro_native
