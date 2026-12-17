#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;
layout(location = 2) in vec3 in_normal;
layout(location = 3) in vec2 in_uv;

// параметры сцены одинаковы для всех объектов.
layout(set = 0, binding = 0, std140) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 camera_direction;
    vec4 ambient;
    vec4 directional_direction;
    vec4 directional_color;
    ivec4 light_counts;
    mat4 sun_view_projection;
    mat4 spot_view_projection;
    ivec4 shadow_options;
} scene;

// параметры модели меняются перед рисованием каждого объекта.
layout(set = 1, binding = 0, std140) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
    vec4 options;
} object;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 vertex_color;
layout(location = 2) out vec3 world_normal;
layout(location = 3) out vec2 uv;

void main() {
    vec4 world = object.model * vec4(in_position, 1.0);
    world_position = world.xyz;
    uv = in_uv;
    vertex_color = in_color;
    // обратная транспонированная матрица сохраняет нормаль при разном масштабе осей.
    world_normal = mat3(object.normal_matrix) * in_normal;
    gl_Position = scene.view_projection * world;
}
