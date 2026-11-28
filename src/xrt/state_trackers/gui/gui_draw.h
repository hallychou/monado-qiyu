// Copyright 2019-2024, Collabora, Ltd.
// Copyright 2024-2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Helpers for drawing common Monado types.
 * @author Jakob Bornecrantz <tbornecrantz@nvidia.com>
 * @ingroup gui
 */

#pragma once

#include "xrt/xrt_defines.h"


#ifdef __cplusplus
extern "C" {
#endif

struct m_ff_vec3_f32;


/*!
 * Draggable vec3, editable.
 *
 * @ingroup gui
 */
void
gui_draw_vec3_f32(const char *name, struct xrt_vec3 *v);

/*!
 * Draggable vec3, editable, with a reset button before it.
 *
 * @ingroup gui
 */
void
gui_draw_vec3_f32_reset(const char *name, struct xrt_vec3 *v, const struct xrt_vec3 *reset);

/*!
 * Draggable quaternion, editable, kept a valid unit rotation.
 *
 * @ingroup gui
 */
void
gui_draw_quat(const char *name, struct xrt_quat *q);

/*!
 * Draggable quaternion, editable, kept a valid unit rotation, with a reset
 * button before it.
 *
 * @ingroup gui
 */
void
gui_draw_quat_reset(const char *name, struct xrt_quat *q, const struct xrt_quat *reset);

/*!
 * Draggable position and orientation, editable.
 *
 * @ingroup gui
 */
void
gui_draw_pose(const char *name, struct xrt_pose *pose);

/*!
 * Draggable position and orientation, editable, with reset buttons before them.
 *
 * @ingroup gui
 */
void
gui_draw_pose_reset(const char *name, struct xrt_pose *pose, const struct xrt_pose *reset);

/*!
 * Colour picker with the name as a label after it.
 *
 * @ingroup gui
 */
void
gui_draw_colour_rgb_f32(const char *name, struct xrt_colour_rgb_f32 *c);

/*!
 * Colour picker with the name as a label after it.
 *
 * @ingroup gui
 */
void
gui_draw_colour_rgb_u8(const char *name, struct xrt_colour_rgb_u8 *c);

/*!
 * Read only nanoseconds, shown both as milliseconds and nanoseconds.
 *
 * @ingroup gui
 */
void
gui_draw_ro_i64_ns(const char *name, int64_t *ns);

/*!
 * Read only latest value of the filter fifo, with a toggle that controls
 * plotting of all values relative to now.
 *
 * @param graphed Toggled by the GUI, the plot is shown if true.
 * @ingroup gui
 */
void
gui_draw_ff_vec3_f32(const char *name, struct m_ff_vec3_f32 *ff, bool *graphed);

/*!
 * Scale percentage slider, -/+ preset buttons and rotate 180 checkbox for an
 * image preview. The widget IDs are fixed, push an ID when drawing more than one
 * in the same window.
 *
 * @param scale      Percentage scale, the slider goes from 20 to 300.
 * @param rotate_180 Toggled by the rotate 180 degrees checkbox.
 * @ingroup gui
 */
void
gui_draw_image_controls(float *scale, bool *rotate_180);


#ifdef __cplusplus
}
#endif
