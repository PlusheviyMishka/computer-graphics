#include <cassert>
#include <cstring>
#include <functional>
#include <string>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

// включаем реальный код лабораторной, чтобы проверить внутренние состояния без изменения приложения.
#include "../source/application.cpp"

using namespace application;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

bool close(float a, float b, float epsilon = 0.0001f) {
    return std::abs(a - b) < epsilon;
}

template<class T>
T readBuffer(const Buffer& buffer, VkDeviceSize offset = 0) {
    T value;
    require(vmaCopyAllocationToMemory(graphics::internal::context.allocator,
        buffer.allocation, offset, &value, sizeof(T)) == VK_SUCCESS, "read uploaded buffer");
    return value;
}

void checkGeometryAndMatrices() {
    const auto vertices = makeVertices();
    require(vertices.size() == 66, "60 expanded polyhedron vertices plus 6 floor vertices");
    std::vector<glm::vec3> unique;
    for (size_t i = 0; i < 60; ++i) {
        const auto& vertex = vertices[i];
        require(close(glm::length(vertex.normal), 1.0f), "unit vertex normal");
        require(glm::dot(vertex.normal, vertex.position) > 0.0f, "outward vertex normal");
        if (std::none_of(unique.begin(), unique.end(), [&](glm::vec3 p) {
            return glm::length(p - vertex.position) < 0.0001f;
        })) unique.push_back(vertex.position);
    }
    require(unique.size() == 12, "12 unique polyhedron positions");
    for (size_t i = 60; i < 66; ++i)
        require(vertices[i].normal == glm::vec3(0,1,0), "floor normals point upward");

    Object object;
    object.controls.position = {3,-2,5};
    object.controls.rotation_degrees = {37,-69,113};
    object.controls.scale = {0.2f,2.7f,1.3f};
    const glm::mat4 model = makeModelMatrix(object);
    const glm::mat3 normal_matrix(glm::transpose(glm::inverse(model)));
    for (size_t i = 0; i < 60; i += 3) {
        const auto& a = vertices[i];
        const auto& b = vertices[i+1];
        const auto& c = vertices[i+2];
        require(glm::length(a.normal - b.normal) < 0.0001f &&
                glm::length(a.normal - c.normal) < 0.0001f, "flat triangle normals");
        glm::vec3 normal = glm::normalize(normal_matrix * a.normal);
        for (glm::vec3 edge : {b.position - a.position, c.position - a.position}) {
            require(close(glm::dot(a.normal, edge), 0.0f), "local normal perpendicular to edge");
            require(close(glm::dot(normal, glm::mat3(model) * edge), 0.0f),
                    "transformed normal perpendicular to transformed edge");
        }
    }

    for (int projection = 0; projection < 2; ++projection) {
        camera.projection = projection;
        const auto matrix = makeProjectionMatrix(1.5f);
        glm::vec4 near_point = matrix * glm::vec4(0,0,-0.1f,1);
        glm::vec4 far_point = matrix * glm::vec4(0,0,-100,1);
        require(close(near_point.z / near_point.w, 0), "near depth is zero");
        require(close(far_point.z / far_point.w, 1), "far depth is one");
        require(matrix[1][1] < 0, "vulkan y coordinate flipped");
    }

    AnimationState animation;
    animation.enabled = animation.playing = true;
    animation.advance(1.0);
    animation.advance(1.05);
    require(close(static_cast<float>(animation.time), 0.05f), "animation advances");
    animation.playing = false;
    animation.advance(7.0);
    require(close(static_cast<float>(animation.time), 0.05f), "animation pauses");
    animation.playing = true;
    animation.advance(7.05);
    require(close(static_cast<float>(animation.time), 0.1f), "animation resumes without jump");
    std::cout << "PASS cpu: actual geometry, normal matrix, projection depths, animation pause\n";
}

void checkUploadedData() {
    require(point_buffer.size >= std::max<size_t>(16, point_lights.size()*sizeof(PointLight)), "point capacity");
    require(spot_buffer.size >= std::max<size_t>(16, spot_lights.size()*sizeof(SpotLight)), "spot capacity");
    require(point_buffer.size <= max_storage_range && spot_buffer.size <= max_storage_range, "storage limit");
    const auto scene = readBuffer<SceneUniforms>(scene_buffer);
    require(scene.light_counts.x == static_cast<int>(point_lights.size()), "point count upload");
    require(scene.light_counts.y == static_cast<int>(spot_lights.size()), "spot count upload");
    require(scene.camera_direction.w == (camera.projection == 1 ? 1.0f : 0.0f), "projection mode upload");
    require(close(glm::length(glm::vec3(scene.directional_direction)), 1.0f), "safe directional normalization");
    if (!point_lights.empty()) {
        size_t last = point_lights.size()-1;
        const auto point = readBuffer<PointLight>(point_buffer, last*sizeof(PointLight));
        require(point.position == point_lights[last].position, "last point position upload");
        require(point.color_intensity == point_lights[last].color_intensity, "last point intensity upload");
    }
    if (!spot_lights.empty()) {
        size_t last = spot_lights.size()-1;
        const auto spot = readBuffer<SpotLight>(spot_buffer, last*sizeof(SpotLight));
        require(spot.position == spot_lights[last].light.position, "last spot position upload");
        require(close(glm::length(glm::vec3(spot.direction)), 1.0f), "safe spot normalization");
        require(close(spot.cone.x, std::cos(glm::radians(spot_lights[last].inner_angle))), "inner cone upload");
        require(close(spot.cone.y, std::cos(glm::radians(spot_lights[last].outer_angle))), "outer cone upload");
        require(spot.cone.x >= spot.cone.y, "valid cone ordering");
    }
    for (uint32_t i = 0; i < object_count; ++i) {
        const auto model = readBuffer<ModelUniforms>(model_buffer, i * model_stride);
        require(model.model == makeModelMatrix(objects[i]), "correct dynamic model offset");
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                require(std::isfinite(model.normal_matrix[c][r]), "finite normal matrix upload");
    }
}

void renderFrames(const std::string& name, int count = 3) {
    for (int frame = 0; frame < count; ++frame) {
        glfwPollEvents();
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        application::update(glfwGetTime());
        ImGui::Render();
        auto fd = graphics::internal::prepare();
        require(fd.command_buffer != VK_NULL_HANDLE, "prepare frame");
        application::render(fd);
        checkUploadedData();
        graphics::internal::submitAndPresent();
    }
    require(vkQueueWaitIdle(graphics::internal::context.graphics_queue) == VK_SUCCESS, "finish scenario");
    std::cout << "PASS gpu: " << name << " (point=" << point_lights.size()
              << ", spot=" << spot_lights.size() << ")\n";
}

}

#ifdef LAB4_CHECKS
#include "lab4_checks.inl"
#endif

int main() {
    GLFWwindow* window = nullptr;
    bool gui_created = false, glfw_backend = false, graphics_ready = false, app_ready = false;
    int status = 0;
    try {
        checkGeometryAndMatrices();
        require(glfwInit() == GLFW_TRUE, "glfw init");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window = glfwCreateWindow(1280,720,"Lab2 hidden integration test",nullptr,nullptr);
        require(window != nullptr, "hidden window");
        gui_created = ImGui::CreateContext() != nullptr;
        require(gui_created, "imgui context");
        ImGui::GetIO().IniFilename = nullptr;
        glfw_backend = ImGui_ImplGlfw_InitForVulkan(window, true);
        require(glfw_backend, "imgui glfw backend");
        uint32_t layer_count = 0;
        require(vkEnumerateInstanceLayerProperties(&layer_count, nullptr) == VK_SUCCESS, "enumerate validation layers");
        std::vector<VkLayerProperties> layers(layer_count);
        require(vkEnumerateInstanceLayerProperties(&layer_count, layers.data()) == VK_SUCCESS, "read validation layers");
        require(std::any_of(layers.begin(), layers.end(), [](const VkLayerProperties& layer) {
            return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        }), "validation layer requested by graphics backend must be available");
        graphics_ready = graphics::internal::initialize(window);
        require(graphics_ready, "graphics initialize");
        app_ready = application::initialize();
        require(app_ready, "application initialize");
#ifdef LAB4_CHECKS
        checkShadows();
#endif

        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
        require(model_stride % properties.limits.minUniformBufferOffsetAlignment == 0, "dynamic offset alignment");
        for (const auto* buffer : {&vertex_buffer, &index_buffer}) {
            VkMemoryPropertyFlags flags;
            vmaGetAllocationMemoryProperties(graphics::internal::context.allocator, buffer->allocation, &flags);
            require(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "geometry in device local memory");
        }
        require(materials[1].specular == 0 && materials[1].emissive == 0, "missing maps use black pixel");
        renderFrames("default scene");
        for (int material = 0; material < int(materials.size()); ++material) {
            for (auto& object : objects) object.material = material;
            for (int flags = 0; flags < 8; ++flags) {
                for (auto& object : objects) {
                    object.animated_sampling = (flags & 1) != 0;
                    object.specular_map = (flags & 2) != 0;
                    object.emissive_map = (flags & 4) != 0;
                    object.uv_scale = 2.5f;
                }
                renderFrames("material " + std::to_string(material) + " flags " + std::to_string(flags));
            }
        }
        pause_textures = true;
        float paused_time = texture_time;
        renderFrames("paused texture animation");
        require(texture_time == paused_time, "texture time stays paused");
        resetScene();
        ambient.w = directional_color.w = 0;
        point_lights.clear(); spot_lights.clear();
        renderFrames("emission in darkness");
        resetScene();
        point_lights.clear();
        spot_lights.clear();
        renderFrames("zero lights");

        for (size_t count : {1,2,3,5,9,17,33,65}) {
            point_lights.resize(count);
            spot_lights.resize(count);
            for (size_t i = 0; i < count; ++i) {
                float offset = static_cast<float>(i)*0.05f;
                point_lights[i].position.x = 2.0f + offset;
                point_lights[i].color_intensity.w = 0.2f + offset;
                spot_lights[i].light.position.x = -3.0f - offset;
                spot_lights[i].light.color_intensity.w = 0.3f + offset;
            }
            renderFrames("storage growth to " + std::to_string(count));
        }

        const auto grown_points = point_buffer.size;
        const auto grown_spots = spot_buffer.size;
        point_lights.clear();
        spot_lights.clear();
        renderFrames("clear grown arrays");
        require(point_buffer.size == grown_points && spot_buffer.size == grown_spots, "reuse grown capacity");
        point_lights.emplace_back();
        spot_lights.emplace_back();
        renderFrames("readd after clear");

        for (float angle : {0.0f, 25.0f, 80.0f}) {
            spot_lights[0].inner_angle = angle;
            spot_lights[0].outer_angle = angle;
            renderFrames("equal cone angles " + std::to_string(angle));
        }
        directional_direction = glm::vec4(0);
        spot_lights[0].light.direction = glm::vec4(0);
        renderFrames("zero ray directions");
        spot_lights[0].inner_angle = 0.0f;
        spot_lights[0].outer_angle = 85.0f;
        renderFrames("wide soft cone");

        objects[0].controls.scale = {0.1f, 3.0f, 1.3f};
        objects[0].controls.rotation_degrees = {37,-69,113};
        objects[1].controls.scale = {2.7f, 0.1f, 0.3f};
        for (int projection = 0; projection < 2; ++projection) {
            camera.projection = projection;
            renderFrames("nonuniform scale projection " + std::to_string(projection));
        }

        show_lights = false;
        renderFrames("hidden markers and cones");
        show_lights = true;
        show_cones = false;
        renderFrames("cubes only");
        show_cones = true;
        objects[0].controls.lighting = false;
        objects[1].controls.vertex_colors = true;
        renderFrames("unlit object and vertex colors");
        resetScene();
        renderFrames("reset after all scenarios");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        status = 1;
    }
    if (app_ready) application::shutdown();
    if (graphics_ready) graphics::internal::shutdown();
    if (glfw_backend) ImGui_ImplGlfw_Shutdown();
    if (gui_created) ImGui::DestroyContext();
    if (window) glfwDestroyWindow(window);
    glfwTerminate();
    if (status == 0) std::cout << "ALL CPU AND GPU SCENARIOS PASSED\n";
    return status;
}
