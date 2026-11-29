// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <android/native_window.h>

#include <stdbool.h>
#include <stdint.h>

#include "xrt/xrt_vulkan_includes.h"

struct vk_bundle;
struct xrt_device;
struct xrt_tracking_origin;

#ifdef __cplusplus
extern "C" {
#endif

bool
qiyu_driver_start_vr(ANativeWindow *window);

void
qiyu_driver_stop_vr(void);

bool
qiyu_driver_output_enabled(void);

bool
qiyu_driver_init_output(struct vk_bundle *vk, uint32_t width, uint32_t height);

void
qiyu_driver_destroy_output(void);

int32_t
qiyu_driver_acquire_output_slot(void);

bool
qiyu_driver_record_output_copy(int32_t slot,
                               VkCommandBuffer command_buffer,
                               VkImage left_source,
                               VkImage right_source,
                               VkExtent2D extent,
                               VkImageLayout source_layout);

bool
qiyu_driver_submit_output_slot(int32_t slot, int64_t frame_id);

void
qiyu_driver_cancel_output_slot(int32_t slot);

bool
qiyu_driver_capture_frame(int64_t frame_id, int64_t *out_display_time_ns);

struct xrt_device *
qiyu_hmd_create(void);

struct xrt_device *
qiyu_controller_create(bool left, struct xrt_tracking_origin *origin);

#ifdef __cplusplus
}
#endif
