#pragma once

#include "graphics_internal.hpp"

namespace application {

// Создание и освобождение ресурсов лабораторной.
bool initialize();
void shutdown();

// Обновление настроек на процессоре и запись команд рисования для видеокарты.
void update(double time);
void render(const graphics::internal::FrameData& fd);

} // Пространство имён application.
