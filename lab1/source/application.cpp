#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>

namespace application {

namespace {

// --- Данные вершин и параметры шейдеров ---
// Вершина содержит положение и цвет; glm::vec3 хранит три компонента.
struct Vertex {
	glm::vec3 position;
	glm::vec3 color;
};

// Порядок полей и их смещения должны совпадать с блоком std140 в обоих шейдерах.
struct alignas(16) SceneUniforms {
	glm::mat4 model{1.0f};
	glm::mat4 view{1.0f};
	glm::mat4 projection{1.0f};
	glm::vec4 tint{1.0f};
	glm::vec4 options{1.0f, 1.0f, 0.0f, 0.0f}; // Цвета вершин, освещение, два неиспользуемых поля.
};

static_assert(offsetof(SceneUniforms, tint) == 192);
static_assert(offsetof(SceneUniforms, options) == 208);
static_assert(sizeof(SceneUniforms) == 224);

// --- Настройки камеры, фигур и анимации ---
// Камера общая для сцены. Преобразования, цвет и время анимации задаются для каждой фигуры.
struct CameraControls {
	int projection = 0; // 0 — перспективная проекция, 1 — ортографическая.
	float field_of_view = 45.0f;
	float orthographic_height = 6.6f;
	float distance = 8.0f;
};

struct SceneControls {
	glm::vec3 position{0.0f};
	glm::vec3 rotation_degrees{0.0f};
	glm::vec3 scale{1.0f};
	glm::vec3 tint{1.0f};
	bool vertex_colors = true;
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
		// Ограничение шага времени предотвращает резкое изменение анимации после сворачивания окна.
		// Время последнего обновления сохраняется и на паузе, исключая её длительность из dt.
		const double dt = previous_update < 0.0 ? 0.0 : std::clamp(now - previous_update, 0.0, 0.1);
		previous_update = now;
		if (enabled && playing) {
			time += dt * speed;
		}
	}
};

// --- Ресурсы сцены ---
// Фигуры используют общую геометрию и конвейер, но отдельные буферы параметров и дескрипторы.
struct Buffer {
	VkBuffer handle = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

struct Object {
	SceneControls controls;
	AnimationState animation;
	Buffer uniform_buffer;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

constexpr uint32_t object_count = 2;
std::array<Object, object_count> objects;
int selected_object = 0;
CameraControls camera;
Buffer vertex_buffer;
Buffer index_buffer;
VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

constexpr float panel_width = 365.0f;
constexpr float panel_margin = 12.0f;

// Восстановление начальных настроек и размещение двух фигур по сторонам от центра.
void resetScene() {
	camera = {};
	selected_object = 0;
	for (auto& object : objects) {
		// Сброс настроек сохраняет созданные ресурсы Vulkan.
		object.controls = {};
		object.animation = {};
	}
	objects[0].controls.position.x = -1.5f;
	objects[1].controls.position.x = 1.5f;
	objects[0].controls.tint = glm::vec3(1.0f, 0.65f, 0.55f);
	objects[1].controls.tint = glm::vec3(0.55f, 0.75f, 1.0f);
}

// --- Геометрия усечённого тетраэдра и цвета вершин ---
// Новая вершина лежит на трети ребра исходного тетраэдра.
Vertex cut(const glm::vec3& from, const glm::vec3& to) {
	const glm::vec3 position = from + (to - from) / 3.0f;
	// Локальные координаты из диапазона [-1, 1] преобразуются в каналы RGB [0, 1].
	return {position, (position + glm::vec3(1.0f)) * 0.5f};
}

std::array<Vertex, 12> makeVertices() {
	const glm::vec3 a{ 1.0f,  1.0f,  1.0f};
	const glm::vec3 b{ 1.0f, -1.0f, -1.0f};
	const glm::vec3 c{-1.0f,  1.0f, -1.0f};
	const glm::vec3 d{-1.0f, -1.0f,  1.0f};

	return {{
		cut(a, b), cut(a, c), cut(a, d), // 0, 1, 2: вокруг вершины A.
		cut(b, a), cut(b, c), cut(b, d), // 3, 4, 5: вокруг вершины B.
		cut(c, a), cut(c, b), cut(c, d), // 6, 7, 8: вокруг вершины C.
		cut(d, a), cut(d, b), cut(d, c), // 9, 10, 11: вокруг вершины D.
	}};
}

// Каждая тройка индексов задаёт треугольник. Порядок обхода направляет грани наружу.
constexpr std::array<uint16_t, 60> indices{
	// Четыре треугольные грани на месте срезанных вершин.
	0, 1, 2,
	5, 4, 3,
	6, 7, 8,
	11, 10, 9,
	// Четыре шестиугольника: каждый разбит на четыре треугольника с общей вершиной.
	0, 3, 4, 0, 4, 7, 0, 7, 6, 0, 6, 1,          // Грань ABC.
	2, 9, 10, 2, 10, 5, 2, 5, 3, 2, 3, 0,        // Грань ABD.
	1, 6, 8, 1, 8, 11, 1, 11, 9, 1, 9, 2,        // Грань ACD.
	5, 10, 11, 5, 11, 8, 5, 8, 7, 5, 7, 4,       // Грань BCD.
};

// --- Траектория движения и матрицы преобразований ---
glm::vec3 trajectoryPosition(double time, float radius, float height) {
	// Восьмёрка в плоскости XZ; колебание по Y делает траекторию объёмной.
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
	// GLM домножает справа: M = T * Rx * Ry * Rz * S.
	// К вершине сначала применяется масштаб, затем повороты, затем перенос.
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
	projection[1][1] *= -1.0f; // В области вывода Vulkan ось Y направлена вниз.
	return projection;
}

// --- Проверка ошибок и работа с памятью Vulkan ---
// VMA выделяет память буферов, копирует данные и освобождает ресурсы.
bool check(VkResult result, const char* operation) {
	if (result != VK_SUCCESS) {
		std::cerr << operation << " failed (VkResult " << result << ")\n";
		return false;
	}
	return true;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer) {
	const VkBufferCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	// Буферы размещаются в памяти, доступной для записи центральному процессору.
	const VmaAllocationCreateInfo allocation{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	return check(vmaCreateBuffer(graphics::internal::context.allocator, &info,
	                            &allocation, &buffer.handle, &buffer.allocation, nullptr),
	             "Create buffer");
}

bool upload(const Buffer& buffer, const void* data, VkDeviceSize size) {
	// VMA при необходимости выполняет сброс кэша памяти, чтобы запись была видна видеокарте.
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

// --- Дескрипторы: доступ шейдеров к параметрам каждой фигуры ---
// Формат наборов общий: в привязке 0 находится один буфер параметров.
bool createDescriptors() {
	const auto device = graphics::internal::context.device;
	const VkDescriptorSetLayoutBinding binding{
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};
	if (!check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr,
	                                       &descriptor_layout), "Create descriptor layout")) {
		return false;
	}

	// Пул резервирует по одному набору и одному дескриптору буфера на фигуру.
	const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, object_count};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = object_count,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};
	if (!check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool),
	           "Create descriptor pool")) {
		return false;
	}

	// Каждая фигура получает отдельный буфер и связанный с ним набор дескрипторов.
	const VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_layout,
	};
	for (auto& object : objects) {
		if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, object.uniform_buffer) ||
		    !check(vkAllocateDescriptorSets(device, &allocate_info, &object.descriptor_set),
		           "Allocate descriptor set")) {
			return false;
		}
		const VkDescriptorBufferInfo buffer_info{object.uniform_buffer.handle, 0, sizeof(SceneUniforms)};
		const VkWriteDescriptorSet write{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = object.descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_info,
		};
		vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
	}
	return true;
}

// --- Загрузка шейдеров и создание графического конвейера ---
// Загрузка скомпилированного SPIR-V и создание модуля шейдера Vulkan.
VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Cannot open " << path << ". Run from the project root.\n";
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

bool createPipeline() {
	const auto& context = graphics::internal::context;
	// Описание доступных конвейеру дескрипторов и подключение обоих шейдеров.
	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_layout,
	};
	if (!check(vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout),
	           "Create pipeline layout")) {
		return false;
	}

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
	// Описание положения и цвета в структуре вершины; индексы объединяются в треугольники.
	const VkVertexInputBindingDescription vertex_binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attributes[]{
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	// Настройки области вывода, отсечения задних граней, проверки глубины и записи цвета.
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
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
	// Размер области вывода задаётся при отрисовке, чтобы учитывать размер окна.
	const VkDynamicState dynamic_states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	// Создание конвейера по заданным настройкам и последующее освобождение модулей шейдеров.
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
	                                                 &info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	return check(result, "Create graphics pipeline");
}

} // Анонимное пространство имён.

// --- Создание и освобождение ресурсов приложения ---
bool initialize() {
	resetScene();
	const auto vertices = makeVertices();
	if (!createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !upload(vertex_buffer, vertices.data(), sizeof(vertices)) ||
	    !createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
	    !upload(index_buffer, indices.data(), sizeof(indices)) ||
	    !createDescriptors() || !createPipeline()) {
		shutdown(); // Освобождение ресурсов при частично выполненной инициализации.
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_layout, nullptr);
	for (auto& object : objects) {
		destroyBuffer(object.uniform_buffer);
		object.descriptor_set = VK_NULL_HANDLE;
	}
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);
	pipeline = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_layout = VK_NULL_HANDLE;
}

// --- Обновление анимации и интерфейс управления ---
void update(double time) {
	// Обновление обеих анимаций по состоянию прошлого кадра, до обработки кнопок.
	for (auto& object : objects) {
		object.animation.advance(time);
	}
	// Панель располагается слева; её высота определяется размером окна.
	const ImVec2 display = ImGui::GetIO().DisplaySize;
	ImGui::SetNextWindowPos(ImVec2(panel_margin, panel_margin), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(std::min(panel_width, std::max(1.0f, display.x - 2 * panel_margin)),
	                              std::max(1.0f, display.y - 2 * panel_margin)), ImGuiCond_Always);
	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
	                               ImGuiWindowFlags_NoCollapse;
	if (ImGui::Begin("CG Lab 1 - Variant 4", nullptr, flags)) {
		ImGui::TextUnformatted("Truncated regular tetrahedron");
		ImGui::TextUnformatted("12 vertices | 4 triangles + 4 hexagons");
		ImGui::PushItemWidth(220.0f);
		ImGui::Combo("Object", &selected_object, "Object 1\0Object 2\0");
		// Проекция и расстояние камеры общие для всей сцены.
		if (ImGui::CollapsingHeader("1. Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Combo("Projection", &camera.projection, "Perspective\0Orthographic\0");
			if (camera.projection == 0) {
				ImGui::SliderFloat("FOV (degrees)", &camera.field_of_view, 20.0f, 90.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			} else {
				ImGui::SliderFloat("View height", &camera.orthographic_height, 2.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			}
			ImGui::SliderFloat("Camera distance", &camera.distance, 3.0f, 18.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		}
		// Остальные элементы управляют выбранной фигурой; её номер используется в идентификаторах ImGui.
		auto& controls = objects[selected_object].controls;
		auto& animation = objects[selected_object].animation;
		ImGui::PushID(selected_object);
		if (ImGui::CollapsingHeader("2. Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::SliderFloat3("Position", &controls.position.x, -3.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat3("Rotation", &controls.rotation_degrees.x, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			// Положительный масштаб предотвращает вырождение граней и сохраняет порядок обхода.
			ImGui::SliderFloat3("Scale", &controls.scale.x, 0.1f, 2.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			if (ImGui::Button("Reset transform")) {
				controls.position = glm::vec3(0.0f);
				controls.rotation_degrees = glm::vec3(0.0f);
				controls.scale = glm::vec3(1.0f);
			}
		}
		if (ImGui::CollapsingHeader("3. Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
			if (ImGui::Checkbox("Enable animation", &animation.enabled) && !animation.enabled) {
				animation.playing = false;
			}
			if (ImGui::Button(animation.playing ? "Pause" : "Play")) {
				animation.enabled = true;
				animation.playing = !animation.playing;
			}
			ImGui::SameLine();
			if (ImGui::Button("Reset animation")) {
				animation.time = 0.0;
				animation.playing = false;
			}
			ImGui::SliderFloat("Speed", &animation.speed, 0.0f, 3.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Path radius", &animation.radius, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Path height", &animation.height, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat3("Spin (deg/s)", &animation.spin_degrees_per_second.x, -90.0f, 90.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::Text("3D figure eight | time: %.2f s", animation.time);
		}
		if (ImGui::CollapsingHeader("4. Object color", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::ColorEdit3("Tint", &controls.tint.x, ImGuiColorEditFlags_Float);
			ImGui::Checkbox("Face lighting", &controls.lighting);
		}
		if (ImGui::CollapsingHeader("5. Vertex colors", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Checkbox("Use vertex colors", &controls.vertex_colors);
			ImGui::TextUnformatted("RGB = (local position + 1) / 2");
			ImGui::TextUnformatted("Final color = vertex color * tint");
		}
		ImGui::PopID();
		ImGui::Separator();
		if (ImGui::Button("Reset all")) {
			resetScene();
		}
		ImGui::PopItemWidth();
	}
	ImGui::End();
}

// --- Отрисовка кадра ---
void render(const graphics::internal::FrameData& fd) {
	const auto& context = graphics::internal::context;
	const float width = static_cast<float>(context.swapchain_extent.width);
	const float height = static_cast<float>(context.swapchain_extent.height);
	// Расчёт общей камеры и области сцены с учётом места для панели в широком окне.
	const float panel_pixels = (panel_width + 2 * panel_margin) * ImGui::GetIO().DisplayFramebufferScale.x;
	const float scene_left = width > panel_pixels + 300.0f ? panel_pixels : 0.0f;
	const float scene_width = width - scene_left;
	const glm::vec3 eye = glm::normalize(glm::vec3(2.5f, 2.0f, 3.5f)) * camera.distance;
	SceneUniforms uniforms;
	uniforms.view = glm::lookAt(eye, glm::vec3(0.0f), glm::vec3(0, 1, 0));
	uniforms.projection = makeProjectionMatrix(scene_width / height);

	// Буферы обеих фигур обновляются после ожидания завершения прошлого кадра в prepare().
	// update() вызывается до этого ожидания, поэтому запись в буферы выполняется в render().
	for (const auto& object : objects) {
		uniforms.model = makeModelMatrix(object);
		uniforms.tint = glm::vec4(object.controls.tint, 1.0f);
		uniforms.options = glm::vec4(object.controls.vertex_colors ? 1.0f : 0.0f,
		                            object.controls.lighting ? 1.0f : 0.0f, 0.0f, 0.0f);
		if (!upload(object.uniform_buffer, &uniforms, sizeof(uniforms))) {
			throw std::runtime_error("Failed to upload object data");
		}
	}
	// Начало записи команд и прохода рисования с очисткой цвета и глубины.
	if (!check(vkResetCommandBuffer(fd.command_buffer, 0), "Reset command buffer")) {
		throw std::runtime_error("Failed to prepare rendering");
	}
	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (!check(vkBeginCommandBuffer(fd.command_buffer, &begin), "Begin command buffer")) {
		throw std::runtime_error("Failed to begin rendering");
	}
	VkClearValue clear[2]{};
	clear[0].color = {{0.025f, 0.035f, 0.055f, 1.0f}};
	clear[1].depthStencil = {1.0f, 0};
	const VkRenderPassBeginInfo render_pass{
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clear,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass, VK_SUBPASS_CONTENTS_INLINE);

	// Установка общей области вывода и привязка общих конвейера и буферов геометрии.
	const VkViewport viewport{scene_left, 0.0f, scene_width, height, 0.0f, 1.0f};
	const VkRect2D scissor{{0, 0}, context.swapchain_extent};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.handle, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
	// Перед каждой командой рисования привязывается набор дескрипторов соответствующей фигуры.
	for (const auto& object : objects) {
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 1, &object.descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	if (!check(vkEndCommandBuffer(fd.command_buffer), "End command buffer")) {
		throw std::runtime_error("Failed to finish rendering");
	}
}

} // Пространство имён application.
