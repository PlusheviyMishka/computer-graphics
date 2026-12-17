#version 450

// --- Входные данные: положение и цвет из буфера вершин ---
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

// Параметры выбранной для рисования фигуры. Порядок полей совпадает с C++.
layout(set = 0, binding = 0, std140) uniform SceneUniforms {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 tint;
    vec4 options;
} scene;

// Передача мирового положения и цвета во фрагментный шейдер.
layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 vertex_color;

// --- Преобразование вершины: модель, камера, проекция ---
void main() {
    vec4 world = scene.model * vec4(in_position, 1.0);
    world_position = world.xyz;
    vertex_color = in_color;
    gl_Position = scene.projection * scene.view * world;
}
