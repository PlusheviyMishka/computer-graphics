#version 450

// --- Данные от вершинного шейдера и выходной цвет фрагмента ---
layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 vertex_color;
layout(location = 0) out vec4 out_color;

// Общий с вершинным шейдером буфер параметров фигуры.
layout(set = 0, binding = 0, std140) uniform SceneUniforms {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 tint;
    vec4 options;
} scene;

void main() {
    // --- Освещение граней ---
    // Нормаль грани вычисляется по производным мирового положения фрагмента.
    vec3 normal = normalize(cross(dFdx(world_position), dFdy(world_position)));
    vec3 light_direction = normalize(vec3(0.4, 0.8, 0.6));
    float brightness = scene.options.y > 0.5
        ? 0.3 + 0.7 * abs(dot(normal, light_direction)) : 1.0;
    // --- Итоговый цвет ---
    // Покомпонентное умножение цвета вершин (или белого) на выбранный оттенок и яркость.
    vec3 base_color = scene.options.x > 0.5 ? vertex_color : vec3(1.0);
    out_color = vec4(base_color * scene.tint.rgb * brightness, 1.0);
}
