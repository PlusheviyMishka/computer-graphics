#version 450

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 vertex_color;
layout(location = 2) in vec3 world_normal;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0, std140) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 camera_direction;
    vec4 ambient;
    vec4 directional_direction;
    vec4 directional_color;
    ivec4 light_counts;
} scene;

struct PointLight {
    vec4 position;
    vec4 color_intensity;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color_intensity;
    vec4 cone;
};

// массивы не имеют фиксированного предела в шейдере.
layout(set = 0, binding = 1, std430) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(set = 0, binding = 2, std430) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(set = 1, binding = 0, std140) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
    vec4 options;
} object;

vec3 safe_normalize(vec3 value) {
    float squared_length = dot(value, value);
    return squared_length > 0.000001 ? value / sqrt(squared_length) : vec3(0.0);
}

// l направлен от поверхности к свету, v — от поверхности к камере.
vec3 blinn_phong(vec3 n, vec3 l, vec3 v, vec3 base_color, vec3 radiance) {
    float diffuse = max(dot(n, l), 0.0);
    if (diffuse <= 0.0) {
        return vec3(0.0);
    }
    vec3 halfway = safe_normalize(l + v);
    float highlight = pow(max(dot(n, halfway), 0.0), max(object.specular.w, 1.0));
    return radiance * (base_color * diffuse + object.specular.rgb * highlight);
}

void main() {
    vec3 base_color = object.albedo.rgb;
    if (object.options.x > 0.5) {
        base_color *= vertex_color;
    }

    // маркеры света и линии конуса сохраняют свой цвет независимо от освещения.
    if (object.options.z > 0.5 || object.options.y < 0.5) {
        out_color = vec4(base_color, 1.0);
        return;
    }

    vec3 n = safe_normalize(world_normal);
    vec3 v = scene.camera_direction.w > 0.5
        ? safe_normalize(-scene.camera_direction.xyz)
        : safe_normalize(scene.camera_position.xyz - world_position);
    vec3 result = base_color * scene.ambient.rgb * scene.ambient.w;

    vec3 l = safe_normalize(-scene.directional_direction.xyz);
    result += blinn_phong(n, l, v, base_color,
                         scene.directional_color.rgb * scene.directional_color.w);

    for (int i = 0; i < min(scene.light_counts.x, point_lights.length()); ++i) {
        PointLight light = point_lights[i];
        vec3 to_light = light.position.xyz - world_position;
        // небольшой предел расстояния защищает от деления на ноль.
        float attenuation = 1.0 / max(dot(to_light, to_light), 0.01);
        vec3 radiance = light.color_intensity.rgb * light.color_intensity.w * attenuation;
        result += blinn_phong(n, safe_normalize(to_light), v, base_color, radiance);
    }

    for (int i = 0; i < min(scene.light_counts.y, spot_lights.length()); ++i) {
        SpotLight light = spot_lights[i];
        vec3 to_light = light.position.xyz - world_position;
        l = safe_normalize(to_light);
        float attenuation = 1.0 / max(dot(to_light, to_light), 0.01);
        float angle_cos = dot(-l, safe_normalize(light.direction.xyz));
        float inner_cos = light.cone.x;
        float outer_cos = light.cone.y;
        // при одинаковых углах получается резкая граница без деления на ноль.
        float cone_factor = inner_cos > outer_cos + 0.000001
            ? smoothstep(outer_cos, inner_cos, angle_cos)
            : step(outer_cos, angle_cos);
        vec3 radiance = light.color_intensity.rgb * light.color_intensity.w
            * attenuation * cone_factor;
        result += blinn_phong(n, l, v, base_color, radiance);
    }

    out_color = vec4(result, 1.0);
}
