#version 450

layout(location = 0) in vec3 in_position;

// Reuse the dynamic model UBO of the material, bound as set 0 in this pipeline.
layout(set = 0, binding = 0, std140) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
    vec4 options;
} object;

layout(push_constant) uniform ShadowPass {
    mat4 light_view_projection;
} shadow;

void main() {
    gl_Position = shadow.light_view_projection * object.model * vec4(in_position, 1.0);
    // Fixed-function rasterization and depth test write the closest depth.
    // A fragment shader and color attachment are unnecessary for opaque geometry.
}
