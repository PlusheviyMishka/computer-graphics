#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <string>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "../third_party/stb_image.h"
#include <iostream>
#include <stdexcept>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>

namespace application {
namespace {

struct Vertex {
    glm::vec3 position;
    glm::vec3 color;
    glm::vec3 normal;
    glm::vec2 uv{};
};

// расположение полей совпадает с std140 в обоих шейдерах.
struct alignas(16) SceneUniforms {
    glm::mat4 view_projection{1.0f};
    glm::vec4 camera_position{};
    glm::vec4 camera_direction{};
    glm::vec4 ambient{};
    glm::vec4 directional_direction{};
    glm::vec4 directional_color{};
    glm::ivec4 light_counts{};

    glm::mat4 sun_view_projection{1.0f};
    glm::mat4 spot_view_projection{1.0f};
    glm::ivec4 shadow_options{}; // sun enabled, spot enabled, PCF, spot index.
};

struct alignas(16) ModelUniforms {
    glm::mat4 model{1.0f};
    glm::mat4 normal_matrix{1.0f};
    glm::vec4 albedo{1.0f};
    glm::vec4 specular{1.0f, 1.0f, 1.0f, 32.0f};
    glm::vec4 options{0.0f, 1.0f, 0.0f, 0.0f};
};

// vec4 упрощает совпадение выравнивания c++ и std430 в storage buffer.
struct PointLight {
    glm::vec4 position{2.0f, 2.0f, 2.0f, 1.0f};
    glm::vec4 color_intensity{1.0f, 0.65f, 0.35f, 12.0f};
};

struct SpotLight {
    glm::vec4 position{-3.0f, 4.0f, 2.0f, 1.0f};
    glm::vec4 direction{0.4f, -1.0f, -0.5f, 0.0f};
    glm::vec4 color_intensity{0.4f, 0.65f, 1.0f, 30.0f};
    glm::vec4 cone{}; // косинусы углов заполняются перед отправкой на gpu.
    // углы интерфейса храним отдельно от структуры gpu, ниже в SpotControls.
};

struct SpotControls {
    SpotLight light;
    float inner_angle = 18.0f;
    float outer_angle = 28.0f;
};

static_assert(sizeof(SceneUniforms) == 304);
static_assert(offsetof(SceneUniforms, sun_view_projection) == 160);
static_assert(offsetof(SceneUniforms, spot_view_projection) == 224);
static_assert(offsetof(SceneUniforms, shadow_options) == 288);
static_assert(offsetof(SceneUniforms, light_counts) == 144);
static_assert(sizeof(ModelUniforms) == 176);
static_assert(offsetof(ModelUniforms, albedo) == 128);
static_assert(sizeof(PointLight) == 32);
static_assert(sizeof(SpotLight) == 64);

struct CameraControls {
    glm::vec3 position{6.0f, 5.0f, 10.0f};
    float yaw = -121.0f;
    float pitch = -24.0f;
    float field_of_view = 45.0f;
    float orthographic_height = 8.0f;
    float speed = 4.0f;
    int projection = 0;
};

struct SceneControls {
    glm::vec3 position{0.0f};
    glm::vec3 rotation_degrees{0.0f};
    glm::vec3 scale{1.0f};
    glm::vec3 tint{1.0f};
    glm::vec3 specular{0.8f};
    float shininess = 32.0f;
    bool vertex_colors = false;
    bool lighting = true;
};

struct AnimationState {
    bool enabled = false;
    bool playing = false;
    float speed = 1.0f;
    float radius = 1.25f;
    float height = 0.6f;
    glm::vec3 spin_degrees_per_second{20.0f, 35.0f, 15.0f};
    double time = 0.0;
    double previous_update = -1.0;

    void advance(double now) {
        // ограничиваем шаг после сворачивания; пауза не копит время.
        double dt = previous_update < 0.0 ? 0.0 : std::clamp(now - previous_update, 0.0, 0.1);
        previous_update = now;
        if (enabled && playing) time += dt * speed;
    }
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct Object {
    SceneControls controls;
    AnimationState animation;
    int material = 0;
    bool animated_sampling = false;
    bool specular_map = true;
    bool emissive_map = true;
    float uv_scale = 1.0f;
    float effect_strength = 0.65f;
    float emissive_strength = 2.0f;
};

constexpr uint32_t object_count = 3; // два тетраэдра и пол.
std::array<Object, object_count> objects;
struct SamplingPush {
    float time, uv_scale, strength, emission;
    uint32_t animated, specular, emissive, padding;
};
static_assert(sizeof(SamplingPush) == 32);
float texture_time = 0.0f;
bool pause_textures = false;
double previous_texture_time = -1.0;
Buffer model_buffer, index_buffer;
VkDeviceSize model_stride = 0;
CameraControls camera;
int selected_object = 0;
int selected_point = 0;
int selected_spot = 0;
glm::vec4 ambient{0.85f, 0.9f, 1.0f, 0.10f};
glm::vec4 directional_direction{-0.5f, -1.0f, -0.4f, 0.0f};
glm::vec4 directional_color{1.0f, 0.95f, 0.85f, 0.65f};
std::vector<PointLight> point_lights;
std::vector<SpotControls> spot_lights;
bool show_lights = true;
bool show_cones = true;
bool show_floor = true;
float cone_length = 3.5f;

struct ShadowControls {
    bool sun = true, spot = true, pcf = true;
    float coverage = 18.0f;
    float constant_bias = 1.25f, slope_bias = 1.75f;
    int spot_index = 0;
};
ShadowControls shadows;
constexpr uint32_t shadow_size = 2048;
struct ShadowMap {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    bool initialized = false;
};
std::array<ShadowMap, 2> shadow_maps;
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
bool createShadowResources();
void writeShadowDescriptors();

Buffer vertex_buffer, scene_buffer, point_buffer, spot_buffer, visualization_buffer;
VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline line_pipeline = VK_NULL_HANDLE;
uint32_t max_storage_range = 0;

constexpr float panel_width = 395.0f;
constexpr float panel_margin = 12.0f;
constexpr float light_marker_size = 0.12f;

glm::vec3 safeDirection(glm::vec3 direction) {
    return glm::dot(direction, direction) > 0.000001f
        ? glm::normalize(direction) : glm::vec3(0.0f, -1.0f, 0.0f);
}

glm::vec3 cameraForward() {
    float yaw = glm::radians(camera.yaw);
    float pitch = glm::radians(camera.pitch);
    return {std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)};
}

void resetScene() {
    camera = {};
    shadows = {};
    selected_object = selected_point = selected_spot = 0;
    for (auto& object : objects) {
        object.controls = {};
        object.animation = {};
    }
    objects[0].controls.position.x = -1.5f;
    objects[1].controls.position.x = 1.5f;
    for (auto& object : objects) {
        object.material = 0;
        object.animated_sampling = false;
        object.specular_map = object.emissive_map = true;
        object.uv_scale = 1.0f;
        object.effect_strength = 0.65f;
        object.emissive_strength = 2.0f;
    }
    objects[0].material = 4;
    objects[1].material = 2;
    objects[1].animated_sampling = true;
    objects[2].material = 5;
    texture_time = 0;
    pause_textures = false;
    objects[0].controls.tint = glm::vec3(1);
    objects[1].controls.tint = glm::vec3(1);
    objects[1].controls.shininess = 96.0f;
    objects[2].controls.tint = glm::vec3(1);
    objects[2].controls.specular = glm::vec3(0.2f);
    ambient = {0.85f, 0.9f, 1.0f, 0.10f};
    directional_direction = {-0.5f, -1.0f, -0.4f, 0.0f};
    directional_color = {1.0f, 0.95f, 0.85f, 0.65f};
    point_lights = {PointLight{}};
    spot_lights = {SpotControls{}};
    show_lights = show_cones = show_floor = true;
    cone_length = 3.5f;
}

// у соседних плоских граней разные нормали, поэтому вершины дублируются.
std::vector<Vertex> makeVertices() {
    const glm::vec3 corners[] = {{1,1,1}, {1,-1,-1}, {-1,1,-1}, {-1,-1,1}};
    std::vector<glm::vec3> cut;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            if (a != b) cut.push_back(corners[a] + (corners[b] - corners[a]) / 3.0f);
    const int indices[] = {
        0,1,2, 5,4,3, 6,7,8, 11,10,9,
        0,3,4, 0,4,7, 0,7,6, 0,6,1,
        2,9,10, 2,10,5, 2,5,3, 2,3,0,
        1,6,8, 1,8,11, 1,11,9, 1,9,2,
        5,10,11, 5,11,8, 5,8,7, 5,7,4
    };
    std::vector<Vertex> vertices;
    for (int i = 0; i < 60; i += 3) {
        glm::vec3 a = cut[indices[i]], b = cut[indices[i+1]], c = cut[indices[i+2]];
        glm::vec3 normal = glm::normalize(glm::cross(b - a, c - a));
        // One planar basis per face: no seams between triangles of a hexagon.
        glm::vec3 tangent = glm::normalize(glm::cross(
            std::abs(normal.y) < 0.9f ? glm::vec3(0,1,0) : glm::vec3(1,0,0), normal));
        glm::vec3 bitangent = glm::cross(normal, tangent);
        for (glm::vec3 position : {a, b, c})
            vertices.push_back({position, (position + glm::vec3(1.0f)) * 0.5f, normal,
                {glm::dot(position, tangent)*0.6f+0.5f, glm::dot(position, bitangent)*0.6f+0.5f}});
    }
    // пол лежит ниже фигур; порядок обхода даёт нормаль вверх.
    const glm::vec3 floor[] = {
        {-6,-1.3f,-6}, {-6,-1.3f,6}, {6,-1.3f,6},
        {-6,-1.3f,-6}, {6,-1.3f,6}, {6,-1.3f,-6}
    };
    for (glm::vec3 position : floor)
        vertices.push_back({position, glm::vec3(1.0f), {0,1,0}, {position.x/3, position.z/3}});
    return vertices;
}

glm::vec3 trajectoryPosition(double time, float radius, float height) {
	// восьмёрка в плоскости XZ; колебание по Y делает траекторию объёмной.
	return {
		radius * static_cast<float>(std::sin(time)),
		height * static_cast<float>(std::sin(3.0 * time)),
		0.5f * radius * static_cast<float>(std::sin(2.0 * time)),
	};
}

glm::mat4 makeModelMatrix(const Object& object) {
	const auto& controls = object.controls;
	const auto& animation = object.animation;
	glm::vec3 position = controls.position;
	glm::vec3 angles = controls.rotation_degrees;
	if (animation.enabled) {
		position += trajectoryPosition(animation.time, animation.radius, animation.height);
		for (int axis = 0; axis < 3; ++axis) {
			angles[axis] += static_cast<float>(std::fmod(
				animation.time * animation.spin_degrees_per_second[axis], 360.0));
		}
	}
	// gLM домножает справа: M = T * Rx * Ry * Rz * S.
	// к вершине сначала применяется масштаб, затем повороты, затем перенос.
	glm::mat4 model = glm::translate(glm::mat4(1.0f), position);
	model = glm::rotate(model, glm::radians(angles.x), glm::vec3(1, 0, 0));
	model = glm::rotate(model, glm::radians(angles.y), glm::vec3(0, 1, 0));
	model = glm::rotate(model, glm::radians(angles.z), glm::vec3(0, 0, 1));
	return glm::scale(model, controls.scale);
}

glm::mat4 makeProjectionMatrix(float aspect) {
	glm::mat4 projection;
	if (camera.projection == 0) {
		projection = glm::perspective(glm::radians(camera.field_of_view), aspect, 0.1f, 100.0f);
	} else {
		const float half_height = camera.orthographic_height * 0.5f;
		projection = glm::ortho(-half_height * aspect, half_height * aspect,
		                       -half_height, half_height, 0.1f, 100.0f);
	}
	projection[1][1] *= -1.0f; // в области вывода Vulkan ось Y направлена вниз.
	return projection;
}

bool check(VkResult result, const char* operation) {
	if (result != VK_SUCCESS) {
		std::cerr << operation << " failed (VkResult " << result << ")\n";
		return false;
	}
	return true;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer) {
    const bool geometry = (usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) != 0;
    if (geometry) usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buffer.size = size;
	const VkBufferCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	// буферы размещаются в памяти, доступной для записи центральному процессору.
	VmaAllocationCreateInfo allocation{};
    allocation.usage = geometry ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO;
    if (geometry) allocation.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    else allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	return check(vmaCreateBuffer(graphics::internal::context.allocator, &info,
	                            &allocation, &buffer.handle, &buffer.allocation, nullptr),
	             "Create buffer");
}

bool upload(const Buffer& buffer, const void* data, VkDeviceSize size) {
	// vMA при необходимости выполняет сброс кэша памяти, чтобы запись была видна видеокарте.
	return check(vmaCopyMemoryToAllocation(graphics::internal::context.allocator,
	                                      data, buffer.allocation, 0, size),
	             "Upload buffer");
}

void destroyBuffer(Buffer& buffer) {
	if (buffer.handle != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.handle, buffer.allocation);
		buffer = {};
	}
}


#include "texture_resources.inl"

bool uploadModel(uint32_t index, const ModelUniforms& model) {
    return check(vmaCopyMemoryToAllocation(graphics::internal::context.allocator, &model,
        model_buffer.allocation, index * model_stride, sizeof(model)), "Upload dynamic model");
}

// вызывается только после ожидания fence в prepare(), когда gpu уже не читает буфер.
bool ensureBuffer(Buffer& buffer, VkDeviceSize needed, VkBufferUsageFlags usage) {
    needed = std::max<VkDeviceSize>(needed, 16);
    if (buffer.size >= needed) return false;
    VkDeviceSize size = std::max(needed, buffer.size * 2);
    if (usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        if (needed > max_storage_range) throw std::runtime_error("Storage buffer is too large");
        size = std::min<VkDeviceSize>(size, max_storage_range);
    }
    Buffer replacement;
    if (!createBuffer(size, usage, replacement)) throw std::runtime_error("Cannot grow buffer");
    destroyBuffer(buffer);
    buffer = replacement;
    return true;
}

void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const Buffer& buffer) {
    const VkDescriptorBufferInfo info{buffer.handle, 0, type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ? sizeof(ModelUniforms) : buffer.size};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set, .dstBinding = binding,
        .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

bool allocateSet(VkDescriptorSetLayout layout, VkDescriptorSet& set) {
    const VkDescriptorSetAllocateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
    };
    return check(vkAllocateDescriptorSets(graphics::internal::context.device, &info, &set), "Allocate set");
}

bool createDescriptors() {
    const auto device = graphics::internal::context.device;
    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 5, .pBindings = scene_bindings,
    };
    if (!check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &scene_layout), "Scene layout")) return false;
    const VkDescriptorSetLayoutBinding model_bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    layout_info.bindingCount = 4;
    layout_info.pBindings = model_bindings;
    if (!check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &model_layout), "Model layout")) return false;
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, uint32_t(materials.size())},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, uint32_t(materials.size() * 3 + 2)},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = uint32_t(materials.size() + 1), .poolSizeCount = 4, .pPoolSizes = sizes,
    };
    if (!check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "Descriptor pool") ||
        !createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_buffer) ||
        !createBuffer(sizeof(PointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_buffer) ||
        !createBuffer(sizeof(SpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_buffer) ||
        !allocateSet(scene_layout, scene_set)) return false;
    writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_buffer);
    writeBufferDescriptor(scene_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_buffer);
    writeBufferDescriptor(scene_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_buffer);
    writeShadowDescriptors();
    if (!createBuffer(model_stride * (object_count + 1), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_buffer)) return false;
    for (auto& material : materials) {
        if (!allocateSet(model_layout, material.set)) return false;
        writeBufferDescriptor(material.set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, model_buffer);
        const uint32_t ids[] = {material.albedo, material.specular, material.emissive};
        for (uint32_t j = 0; j < 3; ++j) {
            VkDescriptorImageInfo image{texture_sampler, textures[ids[j]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = material.set;
            write.dstBinding = j + 1;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &image;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }
    }
    return true;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Cannot open " << path << ". Rebuild to copy shaders next to the executable.\n";
		return VK_NULL_HANDLE;
	}
	const auto size = file.tellg();
	if (size <= 0 || static_cast<size_t>(size) % sizeof(uint32_t) != 0) {
		std::cerr << "Invalid SPIR-V file: " << path << '\n';
		return VK_NULL_HANDLE;
	}
	std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size))) {
		std::cerr << "Cannot read " << path << '\n';
		return VK_NULL_HANDLE;
	}
	const VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = static_cast<size_t>(size),
		.pCode = code.data(),
	};
	VkShaderModule shader = VK_NULL_HANDLE;
	check(vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &shader),
	      "Create shader module");
	return shader;
}

bool createPipeline(bool lines, VkPipeline& result_pipeline) {
	const auto& context = graphics::internal::context;

	const VkShaderModule vertex_shader = loadShader("shaders/tetrahedron.vert.spv");
	const VkShaderModule fragment_shader = loadShader("shaders/tetrahedron.frag.spv");
	if (!vertex_shader || !fragment_shader) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		return false;
	}
	const VkPipelineShaderStageCreateInfo stages[]{
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};
	// описание положения и цвета в структуре вершины; индексы объединяются в треугольники.
	const VkVertexInputBindingDescription vertex_binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attributes[]{
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)},
		{2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
        {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 4,
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	// настройки области вывода, отсечения задних граней, проверки глубины и записи цвета.
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = lines ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_attachment{
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};
	// размер области вывода задаётся при отрисовке, чтобы учитывать размер окна.
	const VkDynamicState dynamic_states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	// создание конвейера по заданным настройкам и последующее освобождение модулей шейдеров.
	const VkGraphicsPipelineCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
	};
	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                 &info, nullptr, &result_pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	return check(result, "Create graphics pipeline");
}


#include "shadow_resources.inl"

// кубики и конусы уже заданы в мировых координатах и используют один unlit-материал.
void addCube(std::vector<Vertex>& vertices, glm::vec3 center, glm::vec3 color) {
    const glm::vec3 corners[] = {
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
        {-1,-1,1}, {1,-1,1}, {1,1,1}, {-1,1,1}
    };
    const int indices[] = {
        0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
        3,7,6, 3,6,2, 0,4,7, 0,7,3, 1,2,6, 1,6,5
    };
    for (int index : indices)
        vertices.push_back({center + corners[index] * light_marker_size, color, {0,1,0}});
}

void addLine(std::vector<Vertex>& vertices, glm::vec3 a, glm::vec3 b) {
    vertices.push_back({a, {1,1,1}, {0,1,0}});
    vertices.push_back({b, {1,1,1}, {0,1,0}});
}

void addCone(std::vector<Vertex>& vertices, const SpotControls& spot, float angle) {
    glm::vec3 position = glm::vec3(spot.light.position);
    glm::vec3 direction = safeDirection(glm::vec3(spot.light.direction));
    glm::vec3 helper = std::abs(direction.y) > 0.99f ? glm::vec3(1,0,0) : glm::vec3(0,1,0);
    glm::vec3 right = glm::normalize(glm::cross(direction, helper));
    glm::vec3 up = glm::cross(right, direction);
    glm::vec3 center = position + direction * cone_length;
    float radius = cone_length * std::tan(glm::radians(angle));
    constexpr int segments = 32;
    for (int i = 0; i < segments; ++i) {
        float a = 2.0f * 3.14159265f * i / segments;
        float b = 2.0f * 3.14159265f * (i+1) / segments;
        glm::vec3 p = center + radius * (std::cos(a) * right + std::sin(a) * up);
        glm::vec3 q = center + radius * (std::cos(b) * right + std::sin(b) * up);
        addLine(vertices, p, q);
        if (i % 8 == 0) addLine(vertices, position, p);
    }
}

void updateCameraInput() {
    const auto& io = ImGui::GetIO();
    float dt = std::min(io.DeltaTime, 0.1f);
    if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        camera.yaw = std::remainder(camera.yaw + io.MouseDelta.x * 0.2f, 360.0f);
        camera.pitch = std::clamp(camera.pitch - io.MouseDelta.y * 0.2f, -89.0f, 89.0f);
    }
    if (!io.WantCaptureKeyboard) {
        glm::vec3 forward = cameraForward();
        glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0,1,0)));
        glm::vec3 movement(0.0f);
        if (ImGui::IsKeyDown(ImGuiKey_W)) movement += forward;
        if (ImGui::IsKeyDown(ImGuiKey_S)) movement -= forward;
        if (ImGui::IsKeyDown(ImGuiKey_D)) movement += right;
        if (ImGui::IsKeyDown(ImGuiKey_A)) movement -= right;
        if (ImGui::IsKeyDown(ImGuiKey_E)) movement.y += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_Q)) movement.y -= 1.0f;
        if (glm::dot(movement, movement) > 0.0f)
            camera.position += glm::normalize(movement) * camera.speed * dt;
    }
}

void cameraUI() {
    ImGui::TextWrapped("WASD: move, Q/E: down/up. Hold right mouse button over the scene to look around.");
    ImGui::DragFloat3("Position", &camera.position.x, 0.05f);
    ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Move speed", &camera.speed, 0.5f, 15.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Combo("Projection", &camera.projection, "Perspective\0Orthographic\0");
    ImGui::SliderFloat("FOV", &camera.field_of_view, 15.0f, 100.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    if (camera.projection == 1)
        ImGui::SliderFloat("View height", &camera.orthographic_height, 2.0f, 25.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Look at origin")) {
        glm::vec3 direction = -camera.position;
        if (glm::dot(direction, direction) > 0.000001f) {
            direction = glm::normalize(direction);
            camera.yaw = glm::degrees(std::atan2(direction.z, direction.x));
            camera.pitch = std::clamp(glm::degrees(std::asin(direction.y)), -89.0f, 89.0f);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset camera")) camera = {};
}

void objectsUI() {
    ImGui::Combo("Object", &selected_object, "Tetrahedron 1\0Tetrahedron 2\0Floor\0");
    ImGui::Checkbox("Show floor", &show_floor);
    auto& controls = objects[selected_object].controls;
    auto& animation = objects[selected_object].animation;
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        auto& object = objects[selected_object];
        if (ImGui::BeginCombo("Texture", materials[object.material].name)) {
            for (int i = 0; i < int(materials.size()); ++i)
                if (ImGui::Selectable(materials[i].name, object.material == i)) object.material = i;
            ImGui::EndCombo();
        }
        ImGui::SliderFloat("UV repeat", &object.uv_scale, 0.25f, 6.0f);
        ImGui::Checkbox("Animated sampling", &object.animated_sampling);
        ImGui::SliderFloat("Mix strength", &object.effect_strength, 0.0f, 1.0f);
        ImGui::Checkbox("Pause textures", &pause_textures);
        ImGui::Checkbox("Specular map", &object.specular_map);
        ImGui::Checkbox("Emissive map", &object.emissive_map);
        ImGui::SliderFloat("Emission", &object.emissive_strength, 0.0f, 5.0f);
        ImGui::TextWrapped("Ceramic uses black 1x1 fallback maps. Energy veins glow without lights.");
        ImGui::ColorEdit3("Albedo tint", &controls.tint.x);
        ImGui::ColorEdit3("Specular color", &controls.specular.x);
        ImGui::SliderFloat("Shininess", &controls.shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Checkbox("Vertex colors", &controls.vertex_colors);
        ImGui::Checkbox("Lighting", &controls.lighting);
    }
    if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Position", &controls.position.x, 0.03f);
        ImGui::SliderFloat3("Rotation", &controls.rotation_degrees.x, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat3("Scale", &controls.scale.x, 0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::Button("Reset transform")) {
            controls.position = glm::vec3(0.0f);
            controls.rotation_degrees = glm::vec3(0.0f);
            controls.scale = glm::vec3(1.0f);
        }
    }
    if (ImGui::CollapsingHeader("Animation")) {
        if (ImGui::Checkbox("Enable animation", &animation.enabled) && !animation.enabled)
            animation.playing = false;
        if (ImGui::Button(animation.playing ? "Pause" : "Play")) {
            animation.enabled = true;
            animation.playing = !animation.playing;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset animation")) {
            animation.time = 0.0;
            animation.playing = false;
        }
        ImGui::SliderFloat("Speed", &animation.speed, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Path radius", &animation.radius, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Path height", &animation.height, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat3("Spin (deg/s)", &animation.spin_degrees_per_second.x, -90.0f, 90.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Text("3D figure eight | time: %.2f s", animation.time);
    }
}

void lightsUI() {
    ImGui::Checkbox("Show light markers", &show_lights);
    ImGui::Checkbox("Show spot cones", &show_cones);
    ImGui::SliderFloat("Cone display length", &cone_length, 0.2f, 8.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::CollapsingHeader("Ambient and directional", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", &ambient.x);
        ImGui::SliderFloat("Ambient intensity", &ambient.w, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::DragFloat3("Ray direction", &directional_direction.x, 0.02f);
        ImGui::ColorEdit3("Sun color", &directional_color.x);
        ImGui::SliderFloat("Sun intensity", &directional_color.w, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add point") && (point_lights.size()+1) * sizeof(PointLight) <= max_storage_range) {
            point_lights.push_back(PointLight{});
            selected_point = static_cast<int>(point_lights.size()) - 1;
        }
        ImGui::SameLine();
        if (ImGui::Button("Remove point") && !point_lights.empty()) {
            point_lights.erase(point_lights.begin() + selected_point);
            selected_point = std::max(0, selected_point - 1);
        }
        ImGui::Text("Count: %d", static_cast<int>(point_lights.size()));
        if (!point_lights.empty()) {
            ImGui::SliderInt("Point index", &selected_point, 0, static_cast<int>(point_lights.size()) - 1, "%d", ImGuiSliderFlags_AlwaysClamp);
            auto& light = point_lights[selected_point];
            ImGui::PushID("point");
            ImGui::DragFloat3("Position", &light.position.x, 0.03f);
            ImGui::ColorEdit3("Color", &light.color_intensity.x);
            ImGui::SliderFloat("Intensity", &light.color_intensity.w, 0.0f, 100.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::PopID();
        }
    }
    if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add spot") && (spot_lights.size()+1) * sizeof(SpotLight) <= max_storage_range) {
            spot_lights.push_back(SpotControls{});
            selected_spot = static_cast<int>(spot_lights.size()) - 1;
        }
        ImGui::SameLine();
        if (ImGui::Button("Remove spot") && !spot_lights.empty()) {
            spot_lights.erase(spot_lights.begin() + selected_spot);
            selected_spot = std::max(0, selected_spot - 1);
        }
        ImGui::Text("Count: %d", static_cast<int>(spot_lights.size()));
        if (!spot_lights.empty()) {
            ImGui::SliderInt("Spot index", &selected_spot, 0, static_cast<int>(spot_lights.size()) - 1, "%d", ImGuiSliderFlags_AlwaysClamp);
            auto& spot = spot_lights[selected_spot];
            ImGui::PushID("spot");
            ImGui::DragFloat3("Position", &spot.light.position.x, 0.03f);
            ImGui::DragFloat3("Direction", &spot.light.direction.x, 0.02f);
            if (ImGui::Button("Aim at origin")) spot.light.direction = glm::vec4(safeDirection(-glm::vec3(spot.light.position)), 0.0f);
            ImGui::ColorEdit3("Color", &spot.light.color_intensity.x);
            ImGui::SliderFloat("Intensity", &spot.light.color_intensity.w, 0.0f, 150.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Inner angle", &spot.inner_angle, 0.0f, 80.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Outer angle", &spot.outer_angle, spot.inner_angle, 85.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
            spot.outer_angle = std::max(spot.inner_angle, spot.outer_angle);
            ImGui::TextWrapped("Angles are half-angles. Equal angles give a hard edge; different angles give a soft edge.");
            ImGui::PopID();
        }
    }
}

} // внутренние функции приложения.

bool initialize() {
    resetScene();
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
    max_storage_range = properties.limits.maxStorageBufferRange;
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    model_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;
    const auto vertices = makeVertices();
    std::vector<uint32_t> indices(vertices.size());
    for (uint32_t i = 0; i < indices.size(); ++i) indices[i] = i;
    if (!createTextures() || !createShadowResources()) { shutdown(); return false; }
    if (!createBuffer(vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
        !uploadDevice(vertex_buffer, vertices.data(), vertices.size() * sizeof(Vertex)) ||
        !createBuffer(indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
        !uploadDevice(index_buffer, indices.data(), indices.size() * sizeof(uint32_t)) || !createDescriptors()) {
        shutdown();
        return false;
    }
    const VkDescriptorSetLayout layouts[] = {scene_layout, model_layout};
    const VkPushConstantRange push_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SamplingPush)};
    const VkPipelineLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2, .pSetLayouts = layouts,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range,
    };
    if (!check(vkCreatePipelineLayout(graphics::internal::context.device, &info, nullptr, &pipeline_layout), "Pipeline layout") ||
        !createPipeline(false, pipeline) || !createPipeline(true, line_pipeline) || !createShadowPipeline()) {
        shutdown();
        return false;
    }
    return true;
}

void shutdown() {
    const auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipeline(context.device, line_pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
    destroyBuffer(model_buffer);
    destroyBuffer(index_buffer);
    destroyShadowResources();
    destroyTextures();
    destroyBuffer(vertex_buffer);
    destroyBuffer(visualization_buffer);
    destroyBuffer(scene_buffer);
    destroyBuffer(point_buffer);
    destroyBuffer(spot_buffer);
    pipeline = line_pipeline = VK_NULL_HANDLE;
    pipeline_layout = VK_NULL_HANDLE;
    descriptor_pool = VK_NULL_HANDLE;
    scene_layout = model_layout = VK_NULL_HANDLE;
}

void update(double time) {
    if (!pause_textures && previous_texture_time >= 0)
        texture_time += float(std::clamp(time - previous_texture_time, 0.0, 0.1));
    previous_texture_time = time;
    for (auto& object : objects) object.animation.advance(time);
    updateCameraInput();
    const ImVec2 display = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(panel_margin, panel_margin), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(std::min(panel_width, std::max(1.0f, display.x - 2*panel_margin)),
                                  std::max(1.0f, display.y - 2*panel_margin)), ImGuiCond_Always);
    if (ImGui::Begin("CG Lab 4 - Shadow mapping", nullptr,
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse)) {
        ImGui::TextUnformatted("Truncated regular tetrahedron");
        ImGui::TextUnformatted("4 triangles + 4 hexagons | Blinn-Phong");
        if (ImGui::Button("Reset demo")) resetScene();
        ImGui::SameLine();
        if (ImGui::Button("Directional only")) {
            point_lights.clear();
            spot_lights.clear();
            selected_point = selected_spot = 0;
        }
        if (ImGui::Button("Darkness (emission demo)")) {
            ambient.w = directional_color.w = 0;
            point_lights.clear(); spot_lights.clear();
            selected_point = selected_spot = 0;
        }
        ImGui::Separator();
        ImGui::PushItemWidth(200.0f);
        if (ImGui::BeginTabBar("Controls")) {
            if (ImGui::BeginTabItem("Shadows")) { shadowsUI(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Camera")) { cameraUI(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Objects")) { objectsUI(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Lights")) { lightsUI(); ImGui::EndTabItem(); }
            if (ImGui::BeginTabItem("Help")) {
                ImGui::TextWrapped("Start with Directional only, then add point and spot lights in Lights. Each light has its own editable parameters.");
                ImGui::Separator();
                ImGui::TextWrapped("Point / spot attenuation: 1 / distance squared. Spot cones show inner and outer half-angles, with a direction line in the middle.");
                ImGui::Separator();
                ImGui::TextWrapped("Higher shininess makes a smaller specular highlight. Disable vertex colors to see the material clearly. Nonuniform scale keeps normals correct.");
                ImGui::Separator();
                ImGui::TextWrapped("Light markers keep their color even when all lighting is disabled. Sun and one selected spot light cast shadows. Other lights remain independent.");
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        ImGui::PopItemWidth();
    }
    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    const auto& context = graphics::internal::context;
    float width = static_cast<float>(context.swapchain_extent.width);
    float height = static_cast<float>(context.swapchain_extent.height);
    float panel_pixels = (panel_width + 2*panel_margin) * ImGui::GetIO().DisplayFramebufferScale.x;
    float scene_left = width > panel_pixels + 300.0f ? panel_pixels : 0.0f;
    float scene_width = width - scene_left;
    glm::vec3 forward = cameraForward();
    SceneUniforms scene;
    scene.view_projection = makeProjectionMatrix(scene_width / height) *
        glm::lookAt(camera.position, camera.position + forward, glm::vec3(0,1,0));
    scene.camera_position = glm::vec4(camera.position, 1.0f);
    scene.camera_direction = glm::vec4(forward, camera.projection == 1 ? 1.0f : 0.0f);
    scene.ambient = ambient;
    scene.directional_direction = glm::vec4(safeDirection(glm::vec3(directional_direction)), 0.0f);
    scene.directional_color = directional_color;
    scene.light_counts = {static_cast<int>(point_lights.size()), static_cast<int>(spot_lights.size()), 0, 0};

    updateShadowUniforms(scene);

    // prepare() уже дождался прошлого кадра: можно писать данные и менять дескрипторы.
    if (!upload(scene_buffer, &scene, sizeof(scene))) throw std::runtime_error("Upload scene failed");
    if (ensureBuffer(point_buffer, point_lights.size() * sizeof(PointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        writeBufferDescriptor(scene_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_buffer);
    if (!point_lights.empty() && !upload(point_buffer, point_lights.data(), point_lights.size() * sizeof(PointLight)))
        throw std::runtime_error("Upload point lights failed");
    std::vector<SpotLight> spots;
    for (const auto& controls : spot_lights) {
        SpotLight light = controls.light;
        light.direction = glm::vec4(safeDirection(glm::vec3(light.direction)), 0.0f);
        light.cone = {std::cos(glm::radians(controls.inner_angle)), std::cos(glm::radians(controls.outer_angle)), 0, 0};
        spots.push_back(light);
    }
    if (ensureBuffer(spot_buffer, spots.size() * sizeof(SpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        writeBufferDescriptor(scene_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_buffer);
    if (!spots.empty() && !upload(spot_buffer, spots.data(), spots.size() * sizeof(SpotLight)))
        throw std::runtime_error("Upload spot lights failed");
    for (uint32_t i = 0; i < object_count; ++i) {
        const auto& object = objects[i];
        ModelUniforms model;
        model.model = makeModelMatrix(object);
        // обратная транспонированная матрица сохраняет перпендикулярность при растяжении.
        model.normal_matrix = glm::transpose(glm::inverse(model.model));
        model.albedo = glm::vec4(object.controls.tint, 1.0f);
        model.specular = glm::vec4(object.controls.specular, object.controls.shininess);
        model.options = {object.controls.vertex_colors ? 1.0f : 0.0f, object.controls.lighting ? 1.0f : 0.0f, 0, 0};
        if (!uploadModel(i, model)) throw std::runtime_error("Upload model failed");
    }

    std::vector<Vertex> markers;
    if (show_lights) {
        for (const auto& light : point_lights) addCube(markers, glm::vec3(light.position), glm::vec3(light.color_intensity));
        for (const auto& spot : spot_lights) addCube(markers, glm::vec3(spot.light.position), glm::vec3(spot.light.color_intensity));
    }
    uint32_t cube_vertices = static_cast<uint32_t>(markers.size());
    if (show_lights && show_cones) {
        for (const auto& spot : spot_lights) {
            addCone(markers, spot, spot.outer_angle);
            if (spot.inner_angle != spot.outer_angle) addCone(markers, spot, spot.inner_angle);
            glm::vec3 start = glm::vec3(spot.light.position);
            addLine(markers, start, start + safeDirection(glm::vec3(spot.light.direction)) * cone_length);
        }
    }
    if (!markers.empty()) {
        ensureBuffer(visualization_buffer, markers.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        ModelUniforms model;
        model.options = {1, 0, 1, 0};
        if (!uploadDevice(visualization_buffer, markers.data(), markers.size() * sizeof(Vertex)) ||
            !uploadModel(object_count, model)) throw std::runtime_error("Upload markers failed");
    }

    if (!check(vkResetCommandBuffer(fd.command_buffer, 0), "Reset command buffer")) throw std::runtime_error("Reset failed");
    const VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (!check(vkBeginCommandBuffer(fd.command_buffer, &begin), "Begin command buffer")) throw std::runtime_error("Begin failed");
    renderShadowMaps(fd.command_buffer, scene);
    VkClearValue clear[2]{};
    clear[0].color = {{0.025f, 0.035f, 0.055f, 1.0f}};
    clear[1].depthStencil = {1.0f, 0};
    const VkRenderPassBeginInfo pass{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer, .renderArea = {.extent = context.swapchain_extent},
        .clearValueCount = 2, .pClearValues = clear,
    };
    vkCmdBeginRenderPass(fd.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{scene_left, 0, scene_width, height, 0, 1};
    const VkRect2D scissor{{0,0}, context.swapchain_extent};
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_set, 0, nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.handle, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.handle, 0, VK_INDEX_TYPE_UINT32);
    for (uint32_t i = 0; i < object_count; ++i) {
        if (i == 2 && !show_floor) continue;
        const auto& object = objects[i];
        const uint32_t dynamic_offset = uint32_t(i * model_stride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
            &materials[object.material].set, 1, &dynamic_offset);
        SamplingPush push{texture_time, object.uv_scale, object.effect_strength, object.emissive_strength,
            uint32_t(object.animated_sampling), uint32_t(object.specular_map), uint32_t(object.emissive_map), 0};
        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDrawIndexed(fd.command_buffer, i == 2 ? 6 : 60, 1, i == 2 ? 60 : 0, 0, 0);
    }
    if (!markers.empty()) {
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &visualization_buffer.handle, &offset);
        const uint32_t dynamic_offset = uint32_t(object_count * model_stride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
            &materials[0].set, 1, &dynamic_offset);
        SamplingPush push{};
        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        if (cube_vertices > 0) vkCmdDraw(fd.command_buffer, cube_vertices, 1, 0, 0);
        if (markers.size() > cube_vertices) {
            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
            vkCmdDraw(fd.command_buffer, static_cast<uint32_t>(markers.size()) - cube_vertices, 1, cube_vertices, 0);
        }
    }
    vkCmdEndRenderPass(fd.command_buffer);
    if (!check(vkEndCommandBuffer(fd.command_buffer), "End command buffer")) throw std::runtime_error("End failed");
}

} // application
