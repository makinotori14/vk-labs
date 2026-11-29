#include "application.hpp"
#include "transforms.hpp"
#include "gpu_resources.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include <imgui.h>

namespace application {

namespace {

struct Vertex {
	glm::vec3 position;
	glm::vec3 normal;
	glm::vec2 uv;
};

// Вершины разделены между гранями, чтобы сохранить плоские нормали пирамиды.
const glm::vec3 positions[] = {
	{-1, -1,  1}, { 1, -1,  1}, { 0,  1,  0}, // Передняя грань.
	{ 1, -1,  1}, { 1, -1, -1}, { 0,  1,  0}, // Правая грань.
	{ 1, -1, -1}, {-1, -1, -1}, { 0,  1,  0}, // Задняя грань.
	{-1, -1, -1}, {-1, -1,  1}, { 0,  1,  0}, // Левая грань.
	{-1, -1, -1}, { 1, -1, -1}, { 1, -1,  1}, // Основание.
	{-1, -1, -1}, { 1, -1,  1}, {-1, -1,  1},
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

Mesh createMesh() {
	Mesh mesh;
	const glm::vec2 side_uv[] = {{0, 1}, {1, 1}, {0.5f, 0}};
	for (size_t i = 0; i < std::size(positions); i += 3) {
		const glm::vec3 normal = glm::normalize(glm::cross(
			positions[i + 1] - positions[i], positions[i + 2] - positions[i]));
		for (size_t j = 0; j < 3; ++j) {
			const auto position = positions[i + j];
			// Боковые грани получают треугольную развёртку; основание — плоскую по XZ.
			const glm::vec2 uv = i < 12 ? side_uv[j]
				: glm::vec2((position.x + 1.0f) * 0.5f, (1.0f - position.z) * 0.5f);
			const auto found = std::find_if(mesh.vertices.begin(), mesh.vertices.end(),
				[&](const Vertex& vertex) {
					return vertex.position == position && vertex.normal == normal && vertex.uv == uv;
				});
			const auto index = uint32_t(found - mesh.vertices.begin());
			if (found == mesh.vertices.end()) {
				mesh.vertices.push_back({position, normal, uv});
			}
			mesh.indices.push_back(index);
		}
	}
	// Пол неподвижен и использует ту же текстуру, что и пирамида.
	const uint32_t floor_start = uint32_t(mesh.vertices.size());
	const Vertex floor_vertices[] = {
		{{-6, -1.05f, -6}, {0, 1, 0}, {0, 0}},
		{{-6, -1.05f,  6}, {0, 1, 0}, {0, 6}},
		{{ 6, -1.05f,  6}, {0, 1, 0}, {6, 6}},
		{{ 6, -1.05f, -6}, {0, 1, 0}, {6, 0}},
	};
	mesh.vertices.insert(mesh.vertices.end(), std::begin(floor_vertices), std::end(floor_vertices));
	for (uint32_t index : {0u, 1u, 2u, 0u, 2u, 3u}) {
		mesh.indices.push_back(floor_start + index);
	}
	return mesh;
}

struct alignas(16) UniformData {
	glm::mat4 model;
	glm::mat4 view_projection;
	glm::mat4 normal_matrix;
	glm::vec4 camera_position;
	glm::vec4 light_direction_intensity;
	glm::vec4 light_color;
	glm::vec4 ambient_color_intensity;
	glm::vec4 specular_shininess;
	glm::mat4 light_view_projection;
};

// Все поля совпадают с расположением std140 в обоих шейдерах.
static_assert(offsetof(UniformData, model) == 0);
static_assert(offsetof(UniformData, view_projection) == 64);
static_assert(offsetof(UniformData, normal_matrix) == 128);
static_assert(offsetof(UniformData, camera_position) == 192);
static_assert(offsetof(UniformData, light_direction_intensity) == 208);
static_assert(offsetof(UniformData, light_color) == 224);
static_assert(offsetof(UniformData, ambient_color_intensity) == 240);
static_assert(offsetof(UniformData, specular_shininess) == 256);
static_assert(offsetof(UniformData, light_view_projection) == 272);
static_assert(sizeof(UniformData) == 336);

struct Controls {
	int projection = 0;
	float rotation_degrees = 0.0f;
	float scale[3] = {1.0f, 1.0f, 1.0f};
	float translation[3] = {0.0f, 0.0f, 0.0f};
	float camera_position[3] = {3.0f, 2.2f, 4.5f};
	float camera_rotation[3] = {-22.13f, 33.69f, 0.0f}; // Pitch, yaw, roll.
	float fov = 45.0f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;
	float light_rotation[2] = {-45.0f, 45.0f}; // Тень видна сбоку от пирамиды уже при запуске.
	float light_color[3] = {1.0f, 1.0f, 1.0f};
	float light_intensity = 1.0f;
	float ambient_color[3] = {1.0f, 1.0f, 1.0f};
	float ambient_intensity = 0.1f;
	float specular[3] = {0.5f, 0.5f, 0.5f};
	float shininess = 32.0f;
	float shadow_area = 12.0f; // Ширина и высота ортографической области в мировых единицах.
	float depth_bias = 1.25f;
	float slope_bias = 1.75f;
};

graphics::resources::Buffer vertex_buffer;
graphics::resources::Buffer index_buffer;
graphics::resources::Texture albedo_texture;
graphics::resources::Texture shadow_map;
constexpr uint32_t shadow_size = 1024;
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
bool shadow_initialized;
VkDeviceSize uniform_stride;
// Отдельные выровненные элементы UBO для пирамиды и неподвижного пола.
constexpr uint32_t model_count = 2;
VkBuffer uniform_buffer;
VmaAllocation uniform_allocation;
void* uniform_mapped_data;
VkDescriptorSetLayout descriptor_set_layout;
VkDescriptorPool descriptor_pool;
VkDescriptorSet descriptor_set;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;
VkPipeline shadow_pipeline;
Controls controls;

// Углы задают ненулевое единичное направление распространения света.
glm::vec3 lightDirection() {
	const float pitch = glm::radians(controls.light_rotation[0]);
	const float yaw = glm::radians(controls.light_rotation[1]);
	return {glm::cos(pitch) * glm::sin(yaw), glm::sin(pitch),
	        -glm::cos(pitch) * glm::cos(yaw)};
}

glm::mat4 calculateLightViewProjection() {
	const glm::vec3 direction = lightDirection();
	// При вертикальном свете выбираем другую ось up, чтобы LookAt не выродилась.
	const glm::vec3 up = glm::abs(direction.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
	const glm::mat4 view = glm::lookAt(-direction * 20.0f, glm::vec3(0), up);
	const float half_area = controls.shadow_area * 0.5f;
	glm::mat4 projection = glm::ortho(-half_area, half_area, -half_area, half_area, 0.1f, 40.0f);
	projection[1][1] *= -1.0f;
	return projection * view;
}

bool createShadowResources() {
	auto& context = graphics::internal::context;
	for (VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
		VkFormatProperties properties{};
		vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
		const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
			| VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
		if ((properties.optimalTilingFeatures & required) == required) {
			shadow_format = format;
			break;
		}
	}
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		return false;
	}
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D, .format = shadow_format,
		.extent = {shadow_size, shadow_size, 1},
		.mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &shadow_map.image, &shadow_map.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_map.image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = shadow_format,
		.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1, .layerCount = 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_map.view) != VK_SUCCESS) {
		return false;
	}
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE, .compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_map.sampler) == VK_SUCCESS;
}

bool createUniformResources() {
	auto& context = graphics::internal::context;
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	uniform_stride = (sizeof(UniformData) + alignment - 1) / alignment * alignment;
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = uniform_stride * model_count, .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	VmaAllocationInfo allocation{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &uniform_buffer, &uniform_allocation, &allocation) != VK_SUCCESS) {
		return false;
	}
	uniform_mapped_data = allocation.pMappedData;

	const VkDescriptorSetLayoutBinding bindings[] = {
		{.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
		{.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
		{.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		 // Immutable comparison sampler работает и без mutableComparisonSamplers в MoltenVK.
		 .pImmutableSamplers = &shadow_map.sampler},
	};
	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = uint32_t(std::size(bindings)), .pBindings = bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorPoolSize pool_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1},
		{.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2},
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1, .poolSizeCount = uint32_t(std::size(pool_sizes)), .pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorSetAllocateInfo set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &descriptor_set_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &set_info, &descriptor_set) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorBufferInfo descriptor_buffer = {
		.buffer = uniform_buffer, .offset = 0, .range = sizeof(UniformData),
	};
	const VkDescriptorImageInfo descriptor_image = {
		.sampler = albedo_texture.sampler, .imageView = albedo_texture.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkDescriptorImageInfo descriptor_shadow = {
		.sampler = shadow_map.sampler, .imageView = shadow_map.view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet writes[] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		 .dstSet = descriptor_set, .dstBinding = 0, .descriptorCount = 1,
		 .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &descriptor_buffer},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		 .dstSet = descriptor_set, .dstBinding = 1, .descriptorCount = 1,
		 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &descriptor_image},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		 .dstSet = descriptor_set, .dstBinding = 2, .descriptorCount = 1,
		 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &descriptor_shadow},
	};
	vkUpdateDescriptorSets(context.device, uint32_t(std::size(writes)), writes, 0, nullptr);
	return true;
}

bool loadShader(const char* path, VkShaderModule& shader) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Не удалось открыть шейдер: " << path << '\n';
		return false;
	}
	const auto size = file.tellg();
	if (size <= 0 || size % sizeof(uint32_t) != 0) {
		std::cerr << "Некорректный шейдер SPIR-V: " << path << '\n';
		return false;
	}
	std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size))) {
		return false;
	}
	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = static_cast<size_t>(size),
		.pCode = code.data(),
	};
	return vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &shader) == VK_SUCCESS;
}

bool createPipeline(bool shadow) {
	auto& context = graphics::internal::context;
	VkShaderModule vertex_shader = VK_NULL_HANDLE;
	VkShaderModule fragment_shader = VK_NULL_HANDLE;
	if (!loadShader(shadow ? APP_SHADER_DIR "/shadow.vert.spv" : APP_SHADER_DIR "/pyramid.vert.spv", vertex_shader)) {
		return false;
	}
	if (!shadow && !loadShader(APP_SHADER_DIR "/pyramid.frag.spv", fragment_shader)) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		 .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex_shader, .pName = "main"},
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		 .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment_shader, .pName = "main"},
	};
	const VkVertexInputBindingDescription binding = {
		.binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription attributes[] = {
		{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position)},
		{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal)},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, uv)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = shadow ? 1u : uint32_t(std::size(attributes)), .pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = shadow ? VK_TRUE : VK_FALSE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = shadow ? 0u : 1u, .pAttachments = &color_attachment,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = shadow ? 3u : 2u, .pDynamicStates = dynamic_states,
	};
	// Только проход теней использует Dynamic Rendering: без VkRenderPass и VkFramebuffer.
	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = shadow ? &rendering_info : nullptr,
		.stageCount = shadow ? 1u : uint32_t(std::size(stages)), .pStages = stages,
		.pVertexInputState = &vertex_input, .pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state, .pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling, .pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending, .pDynamicState = &dynamic_state,
		.layout = pipeline_layout, .renderPass = shadow ? VK_NULL_HANDLE : context.render_pass,
	};
	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr,
	                                                shadow ? &shadow_pipeline : &pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	return result == VK_SUCCESS;
}

} // namespace

bool initialize() {
	const auto mesh = createMesh();
	auto& context = graphics::internal::context;
	if (!graphics::resources::uploadBuffer(mesh.vertices.data(), mesh.vertices.size() * sizeof(Vertex),
	                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::resources::uploadBuffer(mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t),
	                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)) {
		std::cerr << "Не удалось загрузить вершины и индексы пирамиды в GPU\n";
		shutdown();
		return false;
	}
	if (!graphics::resources::loadTexture(APP_TEXTURE_DIR "/checker.png", albedo_texture)) {
		std::cerr << "Не удалось создать текстуру альбедо\n";
		shutdown();
		return false;
	}

	if (!createShadowResources()) {
		std::cerr << "Не удалось создать карту глубины и сэмплер сравнения\n";
		shutdown();
		return false;
	}
	if (!createUniformResources()) {
		std::cerr << "Не удалось создать uniform buffer и дескрипторы сцены\n";
		shutdown();
		return false;
	}
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1, .pSetLayouts = &descriptor_set_layout,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS ||
	    !createPipeline(false) || !createPipeline(true)) {
		std::cerr << "Не удалось создать графический конвейер пирамиды\n";
		shutdown();
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	if (uniform_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
	}
	graphics::resources::destroy(vertex_buffer);
	graphics::resources::destroy(index_buffer);
	graphics::resources::destroy(albedo_texture);
	graphics::resources::destroy(shadow_map);
	pipeline = VK_NULL_HANDLE;
	shadow_pipeline = VK_NULL_HANDLE;
	shadow_initialized = false;
	pipeline_layout = VK_NULL_HANDLE;
	uniform_buffer = VK_NULL_HANDLE;
	uniform_allocation = VK_NULL_HANDLE;
	uniform_mapped_data = nullptr;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;
	descriptor_set = VK_NULL_HANDLE;
}

void update([[maybe_unused]] double time) {
	ImGui::SetNextWindowPos(ImVec2(20, 20), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(410, 620), ImGuiCond_FirstUseEver);
	ImGui::Begin("Pyramid - Shadow mapping");
	if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::TextUnformatted("Directional light, 1024 x 1024 depth map");
		ImGui::SliderFloat("Shadow area", &controls.shadow_area, 2.0f, 30.0f, "%.1f units", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Depth bias", &controls.depth_bias, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Slope bias", &controls.slope_bias, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Camera position", controls.camera_position, 0.05f);
		ImGui::SliderFloat("Pitch", &controls.camera_rotation[0], -180.0f, 180.0f, "%.1f deg");
		ImGui::SliderFloat("Yaw", &controls.camera_rotation[1], -180.0f, 180.0f, "%.1f deg");
		ImGui::SliderFloat("Roll", &controls.camera_rotation[2], -180.0f, 180.0f, "%.1f deg");
		ImGui::Combo("Projection", &controls.projection, "Perspective\0Orthographic\0");
		ImGui::SliderFloat("Field of view", &controls.fov, 10.0f, 120.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
		ImGui::DragFloat("Near plane", &controls.near_plane, 0.01f, 0.01f, controls.far_plane - 0.01f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::DragFloat("Far plane", &controls.far_plane, 0.5f, controls.near_plane + 0.01f, 1000.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Light pitch", &controls.light_rotation[0], -90.0f, 90.0f, "%.1f deg");
		ImGui::SliderFloat("Light yaw", &controls.light_rotation[1], -180.0f, 180.0f, "%.1f deg");
		ImGui::ColorEdit3("Light color", controls.light_color);
		ImGui::SliderFloat("Light intensity", &controls.light_intensity, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient color", controls.ambient_color);
		ImGui::SliderFloat("Ambient intensity", &controls.ambient_intensity, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::TextUnformatted("Albedo: checker.png");
		ImGui::ColorEdit3("Specular color", controls.specular);
		ImGui::SliderFloat("Shininess", &controls.shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	}
	if (ImGui::CollapsingHeader("Model")) {
		ImGui::SliderFloat("Rotation", &controls.rotation_degrees, 0.0f, 360.0f, "%.1f deg");
		ImGui::SliderFloat3("Scale", controls.scale, 0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat3("Position", controls.translation, -3.0f, 3.0f, "%.2f");
	}
	if (ImGui::Button("Reset")) {
		controls = {};
	}
	ImGui::End();
}

bool render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	// prepare() уже дождался fence предыдущего кадра. При одном кадре в работе
	// GPU больше не читает этот UBO, и его можно безопасно обновить.
	const glm::mat4 model = calculateModel(
		glm::vec3(controls.scale[0], controls.scale[1], controls.scale[2]),
		glm::vec3(controls.translation[0], controls.translation[1], controls.translation[2]),
		controls.rotation_degrees);
	const glm::vec3 eye(controls.camera_position[0], controls.camera_position[1], controls.camera_position[2]);
	const UniformData uniforms = {
		.model = model,
		.view_projection = calculateViewProjection(eye,
			glm::vec3(controls.camera_rotation[0], controls.camera_rotation[1], controls.camera_rotation[2]),
			controls.fov, controls.near_plane, controls.far_plane, controls.projection == 1,
			float(context.swapchain_extent.width) / float(context.swapchain_extent.height)),
		// Обратная транспонированная матрица сохраняет нормали при неравномерном масштабе.
		.normal_matrix = glm::transpose(glm::inverse(model)),
		.camera_position = glm::vec4(eye, 1.0f),
		.light_direction_intensity = glm::vec4(lightDirection(), controls.light_intensity),
		.light_color = glm::vec4(controls.light_color[0], controls.light_color[1], controls.light_color[2], 0.0f),
		.ambient_color_intensity = glm::vec4(controls.ambient_color[0], controls.ambient_color[1], controls.ambient_color[2], controls.ambient_intensity),
		.specular_shininess = glm::vec4(controls.specular[0], controls.specular[1], controls.specular[2], controls.shininess),
		.light_view_projection = calculateLightViewProjection(),
	};
	std::memcpy(uniform_mapped_data, &uniforms, sizeof(uniforms));
	UniformData floor_uniforms = uniforms;
	floor_uniforms.model = glm::mat4(1.0f);
	floor_uniforms.normal_matrix = glm::mat4(1.0f);
	std::memcpy(static_cast<char*>(uniform_mapped_data) + uniform_stride, &floor_uniforms, sizeof(floor_uniforms));
	if (vmaFlushAllocation(context.allocator, uniform_allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
		std::cerr << "Не удалось обновить uniform buffer сцены\n";
		return false;
	}
	if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
		return false;
	}
	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(fd.command_buffer, &begin) != VK_SUCCESS) {
		return false;
	}
	const auto draw_scene = [&] {
		const VkDeviceSize offset = 0;
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.handle, &offset);
		vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.handle, 0, VK_INDEX_TYPE_UINT32);
		for (uint32_t model_index = 0; model_index < model_count; ++model_index) {
			const uint32_t dynamic_offset = uint32_t(model_index * uniform_stride);
			vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
			                        pipeline_layout, 0, 1, &descriptor_set, 1, &dynamic_offset);
			const uint32_t pyramid_indices = uint32_t(std::size(positions));
			vkCmdDrawIndexed(fd.command_buffer, model_index == 0 ? pyramid_indices : 6u,
			                 1, model_index == 0 ? 0u : pyramid_indices, 0, 0);
		}
	};

	// Предыдущий кадр читал карту в fragment shader; теперь она снова становится depth attachment.
	VkImageMemoryBarrier shadow_barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_initialized ? VkAccessFlags(VK_ACCESS_SHADER_READ_BIT) : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_map.image,
		.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1, .layerCount = 1},
	};
	vkCmdPipelineBarrier(fd.command_buffer,
	                     shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_barrier);
	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_map.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRenderingInfo shadow_rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {shadow_size, shadow_size}}, .layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};
	vkCmdBeginRendering(fd.command_buffer, &shadow_rendering);
	const VkViewport shadow_viewport = {
		.width = float(shadow_size), .height = float(shadow_size), .minDepth = 0.0f, .maxDepth = 1.0f,
	};
	const VkRect2D shadow_scissor = {.extent = {shadow_size, shadow_size}};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
	vkCmdSetDepthBias(fd.command_buffer, controls.depth_bias, 0.0f, controls.slope_bias);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	draw_scene();
	vkCmdEndRendering(fd.command_buffer);

	// Делаем записанную глубину доступной sampler2DShadow основного прохода.
	shadow_barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	shadow_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	shadow_barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	shadow_barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(fd.command_buffer,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &shadow_barrier);
	shadow_initialized = true;

	const VkClearValue clear_values[] = {
		{.color = {{0.025f, 0.035f, 0.06f, 1.0f}}},
		{.depthStencil = {1.0f, 0}},
	};
	const VkRenderPassBeginInfo render_pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass, .framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = uint32_t(std::size(clear_values)), .pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass, VK_SUBPASS_CONTENTS_INLINE);
	const VkViewport viewport = {
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height), .minDepth = 0.0f, .maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.extent = context.swapchain_extent};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	draw_scene();
	vkCmdEndRenderPass(fd.command_buffer);
	return vkEndCommandBuffer(fd.command_buffer) == VK_SUCCESS;
}

} // namespace application
