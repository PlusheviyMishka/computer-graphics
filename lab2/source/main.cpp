#include <cstdint>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string_view>

#include <iostream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Lab 2 - Camera and Lighting";

GLFWwindow* glfw_window;

bool useExecutableDirectory(const char* argument) {
	std::filesystem::path executable;
#ifdef _WIN32
	wchar_t filename[32768];
	const DWORD length = GetModuleFileNameW(nullptr, filename, 32768);
	if (length == 0 || length == 32768) {
		return false;
	}
	executable = filename;
	(void)argument;
#elif defined(__linux__)
	std::error_code link_error;
	executable = std::filesystem::read_symlink("/proc/self/exe", link_error);
	if (link_error) {
		executable = std::filesystem::absolute(argument);
	}
#else
	executable = std::filesystem::absolute(argument);
#endif
	std::error_code error;
	std::filesystem::current_path(executable.parent_path(), error);
	return !error;
}

} // анонимное пространство имён.

int main(int argc, char* argv[]) {
	int status = EXIT_SUCCESS;
	int frame_limit = 0;
	int rendered_frames = 0;

	// параметр нужен для короткой автоматической проверки с обычным завершением.
	if (argc != 1) {
		if (argc != 3 || std::string_view(argv[1]) != "--frames") {
			std::cerr << "Usage: vulkan-starter-app [--frames N]\n";
			return EXIT_FAILURE;
		}
		const std::string_view value(argv[2]);
		const auto result = std::from_chars(value.data(), value.data() + value.size(), frame_limit);
		if (result.ec != std::errc() || result.ptr != value.data() + value.size() || frame_limit <= 0) {
			std::cerr << "Frame count must be a positive integer\n";
			return EXIT_FAILURE;
		}
	}

	// шейдеры находятся рядом с программой независимо от папки запуска.
	if (!useExecutableDirectory(argv[0])) {
		std::cerr << "Cannot open the executable directory\n";
		return EXIT_FAILURE;
	}

	// создание окна и обработка изменения его размера.
	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	// подготовка интерфейса, основы vulkan и ресурсов лабораторной.
	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize()) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	// главный цикл: события, обновление сцены, отрисовка и показ кадра.
	while (!glfwWindowShouldClose(glfw_window)) {
		const double time = glfwGetTime();

		glfwPollEvents();
		if (glfwWindowShouldClose(glfw_window)) {
			break;
		}
		int width, height;
		glfwGetFramebufferSize(glfw_window, &width, &height);
		if (width == 0 || height == 0) {
			glfwWaitEvents();
			continue;
		}
		ImGui_ImplVulkan_NewFrame();
		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();
		application::update(time);
		ImGui::Render();

		graphics::internal::FrameData fd = graphics::internal::prepare();
		if (fd.command_buffer == VK_NULL_HANDLE) {
			if (!glfwWindowShouldClose(glfw_window)) {
				status = EXIT_FAILURE;
			}
			break;
		}
		try {
			application::render(fd);
		} catch (const std::exception& error) {
			std::cerr << error.what() << '\n';
			status = EXIT_FAILURE;
			break;
		}
		graphics::internal::submitAndPresent();
		if (frame_limit > 0 && ++rendered_frames >= frame_limit) {
			break;
		}
	}

	// освобождение ресурсов в обратном порядке.
	// метки ошибок обеспечивают освобождение ресурсов, созданных до сбоя инициализации.
	application::shutdown();
err_application_init:
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
