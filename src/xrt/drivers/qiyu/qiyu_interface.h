// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <android/native_window.h>

#include <stdbool.h>
#include <stdint.h>

#include "xrt/xrt_vulkan_includes.h"

struct vk_bundle;
struct xrt_device;
struct xrt_fov;
struct xrt_swapchain;
struct xrt_tracking_origin;

#define QIYU_OUTPUT_SLOT_COUNT 4
#define QIYU_OUTPUT_EYE_COUNT 2

#ifdef __cplusplus
extern "C" {
#endif

bool
qiyu_driver_start_vr(ANativeWindow *window);

void
qiyu_driver_pause_vr(void);

bool
qiyu_driver_resume_vr(ANativeWindow *window);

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
qiyu_driver_prepare_output_slot(int32_t slot, VkCommandBuffer cmd);

VkImage
qiyu_driver_get_output_image(int32_t slot, uint32_t eye);

bool
qiyu_driver_submit_output_slot(int32_t slot, int64_t frame_id);

// Experimental path for a full-frame, two-layer GLES projection swapchain.
bool
qiyu_driver_submit_direct_projection(
    struct xrt_swapchain *swapchain,
    uint32_t image_index,
    int64_t frame_id,
    VkFormat format,
    const struct xrt_fov *fovs,
    bool flip_y);

void
qiyu_driver_cancel_output_slot(int32_t slot);

bool
qiyu_driver_capture_frame(int64_t frame_id,
                          int64_t desired_present_time_ns,
                          int64_t frame_period_ns,
                          int64_t *inout_predicted_display_time_ns,
                          int64_t *out_present_to_display_offset_ns);

struct xrt_device *
qiyu_hmd_create(void);

struct xrt_device *
qiyu_controller_create(bool left, struct xrt_tracking_origin *origin);

#ifdef __cplusplus
}
#endif
