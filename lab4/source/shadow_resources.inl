// Included in application.cpp after loadShader/createPipeline.
// Two offscreen depth images: directional light and one selectable spotlight.
bool createShadowResources() {
    const auto& ctx = graphics::internal::context;
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    for (VkFormat candidate : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, candidate, &properties);
        if ((properties.optimalTilingFeatures & needed) == needed) {
            shadow_format = candidate;
            break;
        }
    }
    if (shadow_format == VK_FORMAT_UNDEFINED) {
        std::cerr << "No sampled depth attachment format available\n";
        return false;
    }
    for (auto& map : shadow_maps) {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = shadow_format;
        info.extent = {shadow_size, shadow_size, 1};
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (!check(vmaCreateImage(ctx.allocator, &info, &allocation, &map.image,
                                 &map.allocation, nullptr), "Shadow image")) return false;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = map.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = shadow_format;
        view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (!check(vkCreateImageView(ctx.device, &view, nullptr, &map.view), "Shadow view")) return false;
    }
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    // Nearest comparison is portable; the fragment shader implements optional 3x3 PCF.
    sampler.minFilter = sampler.magFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampler.compareEnable = VK_TRUE;
    sampler.compareOp = VK_COMPARE_OP_LESS;
    return check(vkCreateSampler(ctx.device, &sampler, nullptr, &shadow_sampler), "Comparison sampler");
}

void writeShadowDescriptors() {
    for (uint32_t i = 0; i < shadow_maps.size(); ++i) {
        VkDescriptorImageInfo image{shadow_sampler, shadow_maps[i].view,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = scene_set;
        write.dstBinding = 3 + i;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &image;
        vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
    }
}

bool createShadowPipeline() {
    const auto& ctx = graphics::internal::context;
    const VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &model_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    if (!check(vkCreatePipelineLayout(ctx.device, &layout, nullptr, &shadow_pipeline_layout),
               "Shadow pipeline layout")) return false;
    VkShaderModule shader = loadShader("shaders/shadow.vert.spv");
    if (!shader) return false;
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stage.module = shader;
    stage.pName = "main";
    const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attribute{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)};
    VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex.vertexBindingDescriptionCount = vertex.vertexAttributeDescriptionCount = 1;
    vertex.pVertexBindingDescriptions = &binding;
    vertex.pVertexAttributeDescriptions = &attribute;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE; // The floor is a single-sided surface; include it in the map.
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    raster.depthBiasEnable = VK_TRUE;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 3;
    dynamic.pDynamicStates = states;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = shadow_format;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.pNext = &rendering; // Declare formats instead of a VkRenderPass.
    info.stageCount = 1; // Only the vertex shader.
    info.pStages = &stage;
    info.pVertexInputState = &vertex;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = shadow_pipeline_layout;
    info.renderPass = VK_NULL_HANDLE;
    VkResult result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(ctx.device, shader, nullptr);
    return check(result, "Dynamic shadow pipeline");
}

glm::mat4 lightView(glm::vec3 eye, glm::vec3 direction) {
    direction = safeDirection(direction);
    // Avoid a singular LookAt for a light pointing vertically up or down.
    glm::vec3 up = std::abs(direction.y) > 0.99f ? glm::vec3(0,0,1) : glm::vec3(0,1,0);
    return glm::lookAt(eye, eye + direction, up);
}

void updateShadowUniforms(SceneUniforms& scene) {
    glm::vec3 direction = safeDirection(glm::vec3(directional_direction));
    const float half = shadows.coverage * 0.5f;
    glm::mat4 projection = glm::ortho(-half, half, -half, half, 0.1f, 60.0f);
    projection[1][1] *= -1.0f;
    scene.sun_view_projection = projection * lightView(-direction * 25.0f, direction);
    scene.shadow_options = {shadows.sun ? 1 : 0, 0, shadows.pcf ? 1 : 0, 0};
    if (!spot_lights.empty()) {
        shadows.spot_index = std::clamp(shadows.spot_index, 0, int(spot_lights.size()) - 1);
        const auto& spot = spot_lights[shadows.spot_index];
        // The UI stores a half-angle: full perspective FOV is twice the outer angle.
        projection = glm::perspective(glm::radians(2.0f * std::clamp(spot.outer_angle, 0.5f, 85.0f)),
                                      1.0f, 0.1f, 60.0f);
        projection[1][1] *= -1.0f;
        scene.spot_view_projection = projection * lightView(glm::vec3(spot.light.position),
                                                            glm::vec3(spot.light.direction));
        scene.shadow_options.y = shadows.spot ? 1 : 0;
        scene.shadow_options.w = shadows.spot_index;
    }
}

void renderShadowMaps(VkCommandBuffer cmd, const SceneUniforms& scene) {
    for (uint32_t pass = 0; pass < shadow_maps.size(); ++pass) {
        auto& map = shadow_maps[pass];
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = map.initialized ? VK_ACCESS_SHADER_READ_BIT : 0;
        barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.oldLayout = map.initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = map.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        const VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        vkCmdPipelineBarrier(cmd, map.initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        attachment.imageView = map.view;
        attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea.extent = {shadow_size, shadow_size};
        rendering.layerCount = 1;
        rendering.pDepthAttachment = &attachment;
        vkCmdBeginRendering(cmd, &rendering); // No render pass or framebuffer object.
        const VkViewport viewport{0, 0, float(shadow_size), float(shadow_size), 0, 1};
        const VkRect2D scissor{{0,0}, {shadow_size, shadow_size}};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdSetDepthBias(cmd, shadows.constant_bias, 0.0f, shadows.slope_bias);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.handle, &offset);
        vkCmdBindIndexBuffer(cmd, index_buffer.handle, 0, VK_INDEX_TYPE_UINT32);
        const glm::mat4& vp = pass == 0 ? scene.sun_view_projection : scene.spot_view_projection;
        vkCmdPushConstants(cmd, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(vp), &vp);
        // Sun map is regenerated every frame, even when its application is toggled off.
        // With no spotlight the second map is still cleared and transitioned for valid descriptors.
        if (pass == 0 || !spot_lights.empty()) {
            for (uint32_t i = 0; i < object_count; ++i) {
                if (i == 2 && !show_floor) continue;
                const uint32_t dynamic_offset = uint32_t(i * model_stride);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
                    0, 1, &materials[objects[i].material].set, 1, &dynamic_offset);
                vkCmdDrawIndexed(cmd, i == 2 ? 6 : 60, 1, i == 2 ? 60 : 0, 0, 0);
            }
        }
        vkCmdEndRendering(cmd);
        barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        map.initialized = true;
    }
}

void shadowsUI() {
    ImGui::Text("Two depth maps: %u x %u", shadow_size, shadow_size);
    ImGui::Text("%.1f FPS | %.2f ms", ImGui::GetIO().Framerate, 1000.0f / ImGui::GetIO().Framerate);
    ImGui::Checkbox("Sun shadows", &shadows.sun);
    ImGui::Checkbox("Spot shadows", &shadows.spot);
    ImGui::Checkbox("PCF 3x3", &shadows.pcf);
    ImGui::SliderFloat("Sun coverage", &shadows.coverage, 4.0f, 40.0f, "%.1f units", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Text("Covered area: %.1f x %.1f", shadows.coverage, shadows.coverage);
    ImGui::SliderFloat("Depth bias", &shadows.constant_bias, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Slope bias", &shadows.slope_bias, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (!spot_lights.empty()) {
        shadows.spot_index = std::clamp(shadows.spot_index, 0, int(spot_lights.size()) - 1);
        ImGui::SliderInt("Shadow spot index", &shadows.spot_index, 0, int(spot_lights.size()) - 1);
    } else ImGui::TextUnformatted("No spotlight: add one in Lights.");
    if (ImGui::Button("Sun demo")) {
        resetScene();
        point_lights.clear(); spot_lights.clear();
        objects[1].animated_sampling = false;
        objects[1].emissive_map = false;
        show_lights = show_cones = false;
    }
    ImGui::SameLine();
    if (ImGui::Button("Spot demo")) {
        resetScene();
        directional_color.w = 0;
        point_lights.clear();
        spot_lights[0].light.position = {0,6,4,1};
        spot_lights[0].light.direction = {0,-6,-4,0};
        spot_lights[0].light.color_intensity = {1,0.9f,0.7f,75};
        spot_lights[0].inner_angle = 30;
        spot_lights[0].outer_angle = 42;
        objects[1].animated_sampling = false;
        objects[1].emissive_map = false;
        show_lights = show_cones = false;
    }
    ImGui::TextWrapped("Coverage is the width/height of the sun's orthographic projection. Larger coverage reduces shadow detail at a fixed map resolution.");
    ImGui::TextWrapped("Bias shifts stored depth away from the light: too little causes acne, too much detaches shadows. PCF smooths the edge with nine comparisons.");
    ImGui::TextWrapped("Only direct light is shadowed. Ambient, emission and other light sources remain visible. Light markers are not shadow casters.");
}

void destroyShadowResources() {
    const auto& ctx = graphics::internal::context;
    vkDestroyPipeline(ctx.device, shadow_pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, shadow_pipeline_layout, nullptr);
    vkDestroySampler(ctx.device, shadow_sampler, nullptr);
    for (auto& map : shadow_maps) {
        vkDestroyImageView(ctx.device, map.view, nullptr);
        if (map.image) vmaDestroyImage(ctx.allocator, map.image, map.allocation);
        map = {};
    }
    shadow_pipeline = VK_NULL_HANDLE;
    shadow_pipeline_layout = VK_NULL_HANDLE;
    shadow_sampler = VK_NULL_HANDLE;
    shadow_format = VK_FORMAT_UNDEFINED;
}
