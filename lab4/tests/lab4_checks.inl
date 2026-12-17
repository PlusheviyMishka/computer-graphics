// Read actual GPU depth pixels, independently of the rendering code's bookkeeping.
std::vector<float> readShadow(uint32_t index) {
    const auto& ctx = graphics::internal::context;
    const auto& map = shadow_maps[index];
    const size_t count = size_t(shadow_size) * shadow_size;
    const bool floating = shadow_format == VK_FORMAT_D32_SFLOAT;
    const VkDeviceSize bytes = count * (floating ? 4 : 2);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    Buffer readback;
    require(vmaCreateBuffer(ctx.allocator, &info, &allocation, &readback.handle,
                           &readback.allocation, nullptr) == VK_SUCCESS, "depth readback buffer");
    require(immediate([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = map.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.imageExtent = {shadow_size, shadow_size, 1};
        vkCmdCopyImageToBuffer(cmd, map.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &copy);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferMemoryBarrier host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        host.srcQueueFamilyIndex = host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host.buffer = readback.handle;
        host.size = bytes;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &host, 0, nullptr);
    }), "copy GPU depth");
    std::vector<float> pixels(count);
    if (floating) {
        require(vmaCopyAllocationToMemory(ctx.allocator, readback.allocation, 0, pixels.data(), bytes)
                == VK_SUCCESS, "read float depth");
    } else {
        std::vector<uint16_t> encoded(count);
        require(vmaCopyAllocationToMemory(ctx.allocator, readback.allocation, 0, encoded.data(), bytes)
                == VK_SUCCESS, "read unorm depth");
        std::transform(encoded.begin(), encoded.end(), pixels.begin(), [](uint16_t v) { return v / 65535.0f; });
    }
    destroyBuffer(readback);
    return pixels;
}

float sampledDepth(const std::vector<float>& pixels, glm::mat4 vp, glm::vec3 world, float& reference) {
    glm::vec4 clip = vp * glm::vec4(world,1);
    glm::vec3 ndc = glm::vec3(clip) / clip.w;
    int x = int((ndc.x * 0.5f + 0.5f) * shadow_size);
    int y = int((ndc.y * 0.5f + 0.5f) * shadow_size);
    require(x >= 0 && y >= 0 && x < int(shadow_size) && y < int(shadow_size), "test point in light frustum");
    reference = ndc.z;
    return pixels[size_t(y) * shadow_size + x];
}

void checkShadows() {
    resetScene();
    show_lights = show_cones = false;
    renderFrames("shadow baseline");
    const auto sun = readShadow(0);
    const auto spot = readShadow(1);
    for (const auto* pixels : {&sun, &spot}) {
        require(std::all_of(pixels->begin(), pixels->end(), [](float d) {
            return std::isfinite(d) && d >= 0 && d <= 1;
        }), "depth range [0,1]");
        require(std::count_if(pixels->begin(), pixels->end(), [](float d) { return d < 0.999f; }) > 1000,
                "actual geometry written to depth map");
    }
    SceneUniforms scene;
    updateShadowUniforms(scene);
    // Ray from object center in the sun ray direction must intersect a shadow on the floor.
    const glm::vec3 center(objects[0].controls.position);
    const glm::vec3 ray = safeDirection(glm::vec3(directional_direction));
    const glm::vec3 shadow_point = center + ray * ((-1.3f - center.y) / ray.y);
    float reference;
    float stored = sampledDepth(sun, scene.sun_view_projection, shadow_point, reference);
    require(reference > stored + 0.001f, "floor behind object is occluded by sun");
    stored = sampledDepth(sun, scene.sun_view_projection, {4,-1.3f,3}, reference);
    require(reference < stored, "unoccluded floor passes LESS comparison with bias");
    // The same analytic construction for the perspective spotlight.
    glm::vec3 spot_ray = center - glm::vec3(spot_lights[0].light.position);
    glm::vec3 spot_point = center + spot_ray * ((-1.3f - center.y) / spot_ray.y);
    stored = sampledDepth(spot, scene.spot_view_projection, spot_point, reference);
    require(reference > stored + 0.0001f, "floor behind object is occluded by spotlight");

    objects[0].controls.position.x -= 2;
    renderFrames("moving caster");
    require(readShadow(0) != sun && readShadow(1) != spot, "both maps regenerate after model moves");
    resetScene();
    shadows.sun = shadows.spot = shadows.pcf = false;
    renderFrames("shadows off and hard comparison");
    auto uploaded = readBuffer<SceneUniforms>(scene_buffer);
    require(uploaded.shadow_options.x == 0 && uploaded.shadow_options.y == 0 && uploaded.shadow_options.z == 0,
            "shadow and PCF switches reach GPU");
    for (glm::vec4 direction : {glm::vec4(0,-1,0,0), glm::vec4(0,1,0,0), glm::vec4(0)}) {
        directional_direction = direction;
        spot_lights[0].light.direction = direction;
        renderFrames("vertical or zero light direction");
        uploaded = readBuffer<SceneUniforms>(scene_buffer);
        for (auto matrix : {uploaded.sun_view_projection, uploaded.spot_view_projection})
            for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r)
                require(std::isfinite(matrix[c][r]), "stable LookAt basis");
    }
    resetScene();
    for (float coverage : {4.0f,40.0f}) {
        shadows.coverage = coverage;
        shadows.constant_bias = shadows.slope_bias = coverage == 4 ? 0 : 8;
        renderFrames("coverage and bias extremes");
    }
    spot_lights.resize(3);
    shadows.spot_index = 2;
    renderFrames("selected third spotlight");
    require(readBuffer<SceneUniforms>(scene_buffer).shadow_options.w == 2, "selected shadow index uploaded");
    spot_lights.resize(1);
    renderFrames("removed selected spotlight");
    require(shadows.spot_index == 0, "removed spotlight index clamped");
    spot_lights.clear();
    renderFrames("no spotlight map clear");
    const auto empty = readShadow(1);
    require(std::all_of(empty.begin(), empty.end(), [](float d) { return d == 1; }), "absent spotlight depth cleared");
    require(readBuffer<SceneUniforms>(scene_buffer).shadow_options.y == 0, "absent spotlight shadow disabled");
    resetScene();
    show_floor = false;
    renderFrames("floor hidden in both passes");
    spot_lights[0].outer_angle = spot_lights[0].inner_angle = 0;
    renderFrames("zero cone angle remains finite");
    resetScene();
    std::cout << "PASS shadow readback: sun/spot occlusion, lit floor, map regeneration, controls, edge cases\n";
}
