#pragma once

#include "graphics_internal.hpp"

namespace application {

// создание и освобождение ресурсов лабораторной.
bool initialize();
void shutdown();

// обновление настроек на процессоре и запись команд рисования для видеокарты.
void update(double time);
void render(const graphics::internal::FrameData& fd);

} // пространство имён application.
