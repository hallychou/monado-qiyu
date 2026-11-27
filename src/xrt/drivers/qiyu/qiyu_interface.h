// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <android/native_window.h>

#include <stdbool.h>
#include <stdint.h>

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
qiyu_driver_capture_frame(int64_t frame_id, int64_t *out_display_time_ns);

struct xrt_device *
qiyu_hmd_create(void);

struct xrt_device *
qiyu_controller_create(bool left, struct xrt_tracking_origin *origin);

#ifdef __cplusplus
}
#endif
