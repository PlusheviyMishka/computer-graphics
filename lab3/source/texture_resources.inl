// Included inside application's anonymous namespace, after buffer helpers.
struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
struct Material {
    const char* name;
    uint32_t albedo, specular, emissive;
    VkDescriptorSet set = VK_NULL_HANDLE;
};
struct TextureFile { const char* name; bool srgb; };
constexpr TextureFile texture_files[] = {
    {"black", false}, {"copper_albedo", true}, {"copper_specular", false},
    {"ceramic_albedo", true}, {"energy_albedo", true}, {"energy_specular", false},
    {"energy_emissive", true},
    {"Metal046B_albedo", true}, {"Metal046B_specular", false},
    {"Marble012_albedo", true}, {"Marble012_specular", false},
    {"WoodFloor051_albedo", true}, {"WoodFloor051_specular", false},
    {"Rock030_albedo", true}, {"Rock030_specular", false},
};
std::array<Texture, std::size(texture_files)> textures;
std::array<Material, 7> materials{{
    {"Copper panels", 1, 2, 0}, {"Ceramic tiles (no maps)", 3, 0, 0},
    {"Energy veins", 4, 5, 6},
    {"Weathered metal", 7, 8, 0},
    {"Veined marble", 9, 10, 0},
    {"Oak parquet", 11, 12, 0},
    {"Natural rock", 13, 14, 0},
}};
VkSampler texture_sampler = VK_NULL_HANDLE;
VkCommandPool transfer_pool = VK_NULL_HANDLE;

bool immediate(const std::function<void(VkCommandBuffer)>& record) {
    const auto& ctx = graphics::internal::context;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = transfer_pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    if (!check(vkAllocateCommandBuffers(ctx.device, &alloc, &cmd), "Transfer command")) return false;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = check(vkBeginCommandBuffer(cmd, &begin), "Begin transfer");
    if (ok) {
        record(cmd);
        ok = check(vkEndCommandBuffer(cmd), "End transfer");
    }
    if (ok) {
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        ok = check(vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE), "Submit transfer");
        if (ok) ok = check(vkQueueWaitIdle(ctx.graphics_queue), "Wait transfer");
    }
    vkFreeCommandBuffers(ctx.device, transfer_pool, 1, &cmd);
    return ok;
}

bool uploadDevice(const Buffer& target, const void* data, VkDeviceSize size) {
    Buffer staging;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) return false;
    bool ok = upload(staging, data, size) && immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{0, 0, size};
        vkCmdCopyBuffer(cmd, staging.handle, target.handle, 1, &copy);
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = target.handle;
        barrier.size = size;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
    });
    destroyBuffer(staging);
    return ok;
}

bool loadTexture(const char* path, bool srgb, Texture& texture) {
    int width, height, channels;
    stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
    if (!pixels) {
        std::cerr << "Cannot decode " << path << ": " << stbi_failure_reason() << '\n';
        return false;
    }
    const auto& ctx = graphics::internal::context;
    VkDeviceSize size = VkDeviceSize(width) * height * 4;
    Buffer staging;
    bool ok = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging) && upload(staging, pixels, size);
    stbi_image_free(pixels);
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = {uint32_t(width), uint32_t(height), 1};
    VkFormatProperties format_properties;
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device, info.format, &format_properties);
    const VkFormatFeatureFlags mip_features = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    info.mipLevels = (format_properties.optimalTilingFeatures & mip_features) == mip_features
        ? uint32_t(std::floor(std::log2(std::max(width, height)))) + 1 : 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    allocation.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (ok) ok = check(vmaCreateImage(ctx.allocator, &info, &allocation, &texture.image,
                                     &texture.allocation, nullptr), "Texture image");
    if (ok) ok = immediate([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = texture.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, info.mipLevels, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = info.extent;
        vkCmdCopyBufferToImage(cmd, staging.handle, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        barrier.subresourceRange.levelCount = 1;
        int32_t mip_width = width, mip_height = height;
        for (uint32_t level = 1; level < info.mipLevels; ++level) {
            barrier.subresourceRange.baseMipLevel = level - 1;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            const int32_t next_width = std::max(1, mip_width / 2);
            const int32_t next_height = std::max(1, mip_height / 2);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
            blit.srcOffsets[1] = {mip_width, mip_height, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
            blit.dstOffsets[1] = {next_width, next_height, 1};
            vkCmdBlitImage(cmd, texture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            mip_width = next_width;
            mip_height = next_height;
        }
        barrier.subresourceRange.baseMipLevel = info.mipLevels - 1;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    });
    destroyBuffer(staging);
    if (!ok) return false;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = texture.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, info.mipLevels, 0, 1};
    return check(vkCreateImageView(ctx.device, &view, nullptr, &texture.view), "Texture view");
}

bool createTextures() {
    const auto& ctx = graphics::internal::context;
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = ctx.graphics_queue_index;
    if (!check(vkCreateCommandPool(ctx.device, &pool, nullptr, &transfer_pool), "Transfer pool")) return false;
    for (size_t i = 0; i < textures.size(); ++i) {
        std::string path = std::string("assets/textures/") + texture_files[i].name + ".png";
        if (!loadTexture(path.c_str(), texture_files[i].srgb, textures[i])) return false;
    }
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    return check(vkCreateSampler(ctx.device, &sampler, nullptr, &texture_sampler), "Texture sampler");
}

void destroyTextures() {
    const auto& ctx = graphics::internal::context;
    vkDestroySampler(ctx.device, texture_sampler, nullptr);
    for (auto& texture : textures) {
        vkDestroyImageView(ctx.device, texture.view, nullptr);
        if (texture.image) vmaDestroyImage(ctx.allocator, texture.image, texture.allocation);
        texture = {};
    }
    vkDestroyCommandPool(ctx.device, transfer_pool, nullptr);
    texture_sampler = VK_NULL_HANDLE;
    transfer_pool = VK_NULL_HANDLE;
}
