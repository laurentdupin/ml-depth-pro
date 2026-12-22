#version 450 core
// Adds one image's position embedding to the tokens of every image.
layout(local_size_x = 256) in;
layout(std430, binding = 0) buffer Tokens { float data[]; } tokens;
layout(std430, binding = 1) readonly buffer Position { float data[]; } position;
layout(push_constant) uniform Parameters {
    uint count;
    uint batches;
} parameters;

void main() {
    const uint index = gl_GlobalInvocationID.x;
    if (index >= parameters.count) return;
    tokens.data[gl_GlobalInvocationID.y * parameters.count + index] +=
        position.data[index];
}
