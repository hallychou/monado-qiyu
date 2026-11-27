// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#include "xrt/xrt_config_drivers.h"
#include "xrt/xrt_prober.h"
#include "xrt/xrt_system.h"

#include "android/android_globals.h"
#include "util/u_misc.h"

#include "target_builder_helpers.h"
#include "target_builder_interface.h"
#include "qiyu/qiyu_interface.h"

#include <cstdlib>

namespace {

const char *driver_list[] = {"qiyu"};

xrt_result_t
qiyu_estimate_system(xrt_builder *, cJSON *, xrt_prober *, xrt_builder_estimate *estimate)
{
	const bool in_process = android_globals_get_activity() != nullptr;
	estimate->certain.head = in_process;
	estimate->certain.left = in_process;
	estimate->certain.right = in_process;
	estimate->priority = in_process ? 100 : -100;
	return XRT_SUCCESS;
}

xrt_result_t
qiyu_open_system(xrt_builder *,
                 cJSON *,
                 xrt_prober *,
                 xrt_tracking_origin *,
                 xrt_system_devices *xsysd,
                 xrt_frame_context *,
                 t_builder_options *tbo)
{
	xrt_device *head = qiyu_hmd_create();
	if (head == nullptr) {
		return XRT_ERROR_DEVICE_CREATION_FAILED;
	}
	xrt_device *left = qiyu_controller_create(true, head->tracking_origin);
	xrt_device *right = qiyu_controller_create(false, head->tracking_origin);
	if (left == nullptr || right == nullptr) {
		if (left != nullptr) {
			left->destroy(left);
		}
		if (right != nullptr) {
			right->destroy(right);
		}
		head->destroy(head);
		return XRT_ERROR_DEVICE_CREATION_FAILED;
	}

	xsysd->static_xdevs[xsysd->static_xdev_count++] = head;
	xsysd->static_xdevs[xsysd->static_xdev_count++] = left;
	xsysd->static_xdevs[xsysd->static_xdev_count++] = right;
	tbo->head = head;
	tbo->left = left;
	tbo->right = right;
	return XRT_SUCCESS;
}

void
qiyu_builder_destroy(xrt_builder *xb)
{
	std::free(xb);
}

} // namespace

extern "C" xrt_builder *
t_builder_qiyu_create()
{
	auto *builder = U_TYPED_CALLOC(t_builder);
	builder->base.estimate_system = qiyu_estimate_system;
	builder->base.open_system = t_builder_open_system_static_roles;
	builder->base.destroy = qiyu_builder_destroy;
	builder->base.identifier = "qiyu";
	builder->base.name = "Qiyu headset builder";
	builder->base.driver_identifiers = driver_list;
	builder->base.driver_identifier_count = ARRAY_SIZE(driver_list);
	builder->base.exclude_from_automatic_discovery = false;
	builder->open_system_static_roles = qiyu_open_system;
	return &builder->base;
}
