#version 450

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 vertex_color;
layout(location = 2) in vec3 world_normal;
layout(location = 3) in vec2 uv;
layout(set = 1, binding = 1) uniform sampler2D albedo_map;
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;
layout(push_constant) uniform Sampling {
    float time;
    float uv_scale;
    float strength;
    float emission;
    uint animated;
    uint specular;
    uint emissive;
    uint padding;
} effect;
vec3 specular_texel;

// Comparison samplers return visibility, not the stored depth.
layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow;
layout(set = 0, binding = 4) uniform sampler2DShadow spot_shadow;

vec3 sampleMaterial(sampler2D image, vec2 coords) {
    vec3 first = texture(image, coords).rgb;
    if (effect.animated == 0u) return first;
    vec2 drift = vec2(effect.time * 0.07, -effect.time * 0.045);
    vec2 warped = coords * 1.7 + drift + 0.06 * sin(coords.yx * 12.0 + effect.time);
    vec3 second = texture(image, warped).rgb;
    return mix(first, second, effect.strength * (0.5 + 0.25 * sin(effect.time)));
}
layout(location = 0) out vec4 out_color;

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
    return radiance * (base_color * diffuse + object.specular.rgb * specular_texel * highlight);
}

// World -> light clip -> normalized device coordinates -> shadow texture.
float shadowVisibility(sampler2DShadow depth_map, mat4 light_vp) {
    vec4 clip = light_vp * vec4(world_position, 1.0);
    if (clip.w <= 0.0) return 1.0; // Behind a perspective light.
    vec3 ndc = clip.xyz / clip.w;
    vec2 shadow_uv = ndc.xy * 0.5 + 0.5;
    // Vulkan depth is already [0,1]; only x/y need remapping.
    if (ndc.z <= 0.0 || ndc.z >= 1.0 ||
        any(lessThan(shadow_uv, vec2(0))) || any(greaterThan(shadow_uv, vec2(1))))
        return 1.0;
    if (scene.shadow_options.z == 0)
        return texture(depth_map, vec3(shadow_uv, ndc.z));
    vec2 texel = 1.0 / vec2(textureSize(depth_map, 0));
    float visible = 0.0;
    // PCF averages nine comparison results, not nine depth values.
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            visible += texture(depth_map, vec3(shadow_uv + vec2(x,y) * texel, ndc.z));
    return visible / 9.0;
}

void main() {
    // Light markers bypass material sampling.
    if (object.options.z > 0.5) {
        out_color = vec4(object.albedo.rgb * vertex_color, 1.0);
        return;
    }
    vec2 coords = uv * effect.uv_scale;
    vec3 base_color = sampleMaterial(albedo_map, coords) * object.albedo.rgb;
    if (effect.animated != 0u) {
        // Time-dependent RGB modulation in addition to two texture lookups.
        base_color *= mix(vec3(1), 0.65 + 0.35 * sin(vec3(0,2,4) + effect.time), effect.strength);
    }
    if (object.options.x > 0.5) base_color *= vertex_color;
    specular_texel = effect.specular != 0u ? sampleMaterial(specular_map, coords) : vec3(0);
    vec3 emission = effect.emissive != 0u
        ? sampleMaterial(emissive_map, coords) * effect.emission : vec3(0);
    if (object.options.y < 0.5) {
        out_color = vec4(base_color + emission, 1);
        return;
    }

    vec3 n = safe_normalize(world_normal);
    vec3 v = scene.camera_direction.w > 0.5
        ? safe_normalize(-scene.camera_direction.xyz)
        : safe_normalize(scene.camera_position.xyz - world_position);
    vec3 result = base_color * scene.ambient.rgb * scene.ambient.w;

    vec3 l = safe_normalize(-scene.directional_direction.xyz);
    float sun_visibility = scene.shadow_options.x != 0
        ? shadowVisibility(sun_shadow, scene.sun_view_projection) : 1.0;
    result += sun_visibility * blinn_phong(n, l, v, base_color,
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
        float spot_visibility = scene.shadow_options.y != 0 && i == scene.shadow_options.w
            ? shadowVisibility(spot_shadow, scene.spot_view_projection) : 1.0;
        result += spot_visibility * blinn_phong(n, l, v, base_color, radiance);
    }

    out_color = vec4(result + emission, 1.0);
}
