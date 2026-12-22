#pragma once

#include <functional>
#include <inferbridge/native_harness_int8_workspace.h>
#include <inferbridge/native_harness_precision.h>
#include "vulkan.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace depth_pro_native {

#include <inferbridge/vulkan/operators/convolution_kernels.h>
#include <inferbridge/vulkan/operators/attention_kernels.h>
#include <inferbridge/vulkan/operators/linear_kernels.h>

class VulkanOperators {
public:
    explicit VulkanOperators(
        VulkanContext& context, bool half_arithmetic = true);

    void linear(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t rows,
        std::uint32_t input_columns,
        std::uint32_t output_columns,
        bool gelu,
        bool block16 = false,
        bool half_weight = false,
        bool vectorized = false,
        std::uint32_t vector_tile = 0);
    void linear_int8(
        VulkanBuffer& output, const VulkanBuffer& input,
        const VulkanBuffer& packed_weight,
        const VulkanBuffer& weight_scales, const VulkanBuffer& bias,
        std::uint32_t rows, std::uint32_t input_columns,
        std::uint32_t output_columns, bool gelu = false);

    void layer_norm(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t rows,
        std::uint32_t columns,
        float epsilon);

    void add_scaled(
        VulkanBuffer& output,
        const VulkanBuffer& residual,
        const VulkanBuffer& addend,
        const VulkanBuffer& scale,
        std::uint32_t count,
        std::uint32_t columns);

    void attention_head64(
        VulkanBuffer& output,
        const VulkanBuffer& qkv,
        std::uint32_t tokens,
        std::uint32_t heads,
        std::uint32_t batches = 1);

    void prepare_tokens(
        VulkanBuffer& output,
        const VulkanBuffer& image,
        const VulkanBuffer& patch_weight,
        const VulkanBuffer& patch_bias,
        const VulkanBuffer& class_token,
        const VulkanBuffer& position,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t embedding,
        std::uint32_t batches = 1);

    void project_tokens(
        VulkanBuffer& output,
        const VulkanBuffer& tokens,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t width,
        std::uint32_t height,
        std::uint32_t embedding,
        std::uint32_t output_channels,
        bool half_weight = false,
        std::uint32_t batches = 1);

    void conv2d(
        VulkanBuffer& output, const VulkanBuffer& input,
        const VulkanBuffer& weight, const VulkanBuffer& bias,
        std::uint32_t input_width, std::uint32_t input_height,
        std::uint32_t input_channels, std::uint32_t output_channels,
        std::uint32_t kernel, std::uint32_t stride,
        std::uint32_t padding, bool has_bias, bool half_weight = false,
        std::uint32_t batches = 1,
        std::uint32_t activation = 0u,
        const VulkanBuffer* residual = nullptr);

    void conv_transpose_nonoverlap(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t input_channels,
        std::uint32_t output_channels,
        std::uint32_t kernel,
        bool half_weight = false,
        std::uint32_t batches = 1);

    void bilinear_align_true(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t output_width,
        std::uint32_t output_height,
        std::uint32_t channels,
        std::uint32_t batches = 1);
    void bilinear_align_true_image(
        VulkanImage& output,
        const VulkanBuffer& input,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t output_width,
        std::uint32_t output_height);

    void relu(VulkanBuffer& output, const VulkanBuffer& input, std::uint32_t count);

    void add(
        VulkanBuffer& output,
        const VulkanBuffer& left,
        const VulkanBuffer& right,
        std::uint32_t count);

    void prepare_tokens16(
        VulkanBuffer& output,
        const VulkanBuffer& image,
        const VulkanBuffer& patch_weight,
        const VulkanBuffer& patch_bias,
        const VulkanBuffer& class_token,
        const VulkanBuffer& position,
        std::uint32_t batches = 1);
    void tokens_to_nchw(
        VulkanBuffer& output,
        const VulkanBuffer& tokens,
        std::uint32_t channels,
        std::uint32_t batch_index = 0);
    void merge_patch(
        VulkanBuffer& output,
        const VulkanBuffer& patch,
        std::uint32_t channels,
        std::uint32_t steps,
        std::uint32_t padding,
        std::uint32_t patch_index);
    void concatenate(
        VulkanBuffer& output,
        const VulkanBuffer& first,
        const VulkanBuffer& second,
        std::uint32_t first_count,
        std::uint32_t second_count);
    void bilinear_half_pixel(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t output_width,
        std::uint32_t output_height,
        std::uint32_t channels);
    void scale_inverse(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& fov,
        std::uint32_t count);
    void reciprocal_depth(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        std::uint32_t count);

private:
    VulkanContext& context_;
    ConvolutionKernels convolution_;
    LinearKernels linear_kernels_;
    AttentionKernels attention_kernels_;
    VulkanPipeline linear_;
    VulkanPipeline linear16_;
    VulkanPipeline linear_vec4_;
    VulkanPipeline linear_vec8_;
    VulkanPipeline linear_vec16_;
    VulkanPipeline gelu_;
    VulkanPipeline layer_norm_;
    VulkanPipeline layer_norm_parallel_;
    VulkanPipeline add_scaled_;
    VulkanPipeline prepare_tokens_;
    VulkanPipeline position_bicubic_;
    VulkanPipeline add_position_;
    VulkanPipeline add_;
    VulkanPipeline project_tokens_;
    VulkanPipeline project_tokens_half_;
    VulkanPipeline bilinear_align_true_;
    VulkanPipeline bilinear_align_true_image_;
    VulkanPipeline relu_;
    VulkanPipeline add_batch_position_;
    VulkanPipeline tokens_to_nchw_;
    VulkanPipeline merge_patch_;
    VulkanPipeline concatenate_;
    VulkanPipeline bilinear_half_pixel_;
    VulkanPipeline scale_inverse_;
    VulkanPipeline reciprocal_depth_;
};

}  // namespace depth_pro_native
