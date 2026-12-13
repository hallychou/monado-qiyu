// Copyright 2019-2020, Collabora, Ltd.
// Copyright 2024-2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Swapchain entrypoints for the OpenXR state tracker.
 * @author Jakob Bornecrantz <jakob@collabora.com>
 * @ingroup oxr_api
 */

#include "xrt/xrt_compiler.h"

#include "util/u_debug.h"
#include "util/u_trace_marker.h"

#include "oxr_chain.h"
#include "oxr_objects.h"
#include "oxr_logger.h"
#include "oxr_two_call.h"

#include "oxr_api_funcs.h"
#include "oxr_api_verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <inttypes.h>

#include "os/os_time.h"

static atomic_uint g_create_swapchain_trace_count;
static atomic_uint g_enumerate_swapchain_images_trace_count;
static atomic_uint g_acquire_swapchain_image_trace_count;
static atomic_uint g_wait_swapchain_image_trace_count;
static atomic_uint g_release_swapchain_image_trace_count;

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrEnumerateSwapchainFormats(XrSession session,
                                uint32_t formatCapacityInput,
                                uint32_t *formatCountOutput,
                                int64_t *formats)
{
	OXR_TRACE_MARKER();

	struct oxr_session *sess;
	struct oxr_logger log;
	OXR_VERIFY_SESSION_AND_INIT_LOG(&log, session, sess, "xrEnumerateSwapchainFormats");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sess);

	XrResult res = oxr_session_enumerate_formats(&log, sess, formatCapacityInput, formatCountOutput, formats);
	if (XR_SUCCEEDED(res) && formatCountOutput != NULL) {
		oxr_log(&log, "Diagnostic swapchain formats: count=%u capacity=%u", *formatCountOutput,
		        formatCapacityInput);
		uint32_t count = formatCapacityInput;
		if (count > *formatCountOutput) {
			count = *formatCountOutput;
		}
		if (formats != NULL) {
			for (uint32_t i = 0; i < count; ++i) {
				oxr_log(&log, "Diagnostic swapchain format[%u]=0x%08" PRIx64, i, (uint64_t)formats[i]);
			}
		}
	}
	return res;
}

#ifdef OXR_HAVE_EXT_enumerate_swapchain_formats2
XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrEnumerateSwapchainFormats2EXT(XrSession session,
                                    XrSwapchainFormatsEnumerateInfoEXT *enumerateInfo,
                                    uint32_t formatCapacityInput,
                                    uint32_t *formatCountOutput,
                                    int64_t *formats)
{
	OXR_TRACE_MARKER();

	struct oxr_session *sess;
	struct oxr_logger log;
	OXR_VERIFY_SESSION_AND_INIT_LOG(&log, session, sess, "xrEnumerateSwapchainFormats2EXT");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sess);
	OXR_VERIFY_EXTENSION(&log, sess->sys->inst, EXT_enumerate_swapchain_formats2);

	return oxr_session_enumerate_formats2(&log, sess, enumerateInfo, formatCapacityInput, formatCountOutput,
	                                      formats);
}
#endif

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrCreateSwapchain(XrSession session, const XrSwapchainCreateInfo *createInfo, XrSwapchain *out_swapchain)
{
	OXR_TRACE_MARKER();

	XrResult ret;
	struct oxr_session *sess;
	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SESSION_AND_INIT_LOG(&log, session, sess, "xrCreateSwapchain");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sess);
	if (sess->compositor == NULL) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Is illegal in headless sessions");
	}
	unsigned int trace_index =
	    atomic_fetch_add_explicit(&g_create_swapchain_trace_count, 1, memory_order_relaxed);
	if (trace_index < 8) {
		oxr_log(&log,
		        "Frame trace: xrCreateSwapchain entered (%ux%u format=%" PRId64
		        " samples=%u array=%u usage=0x%08" PRIx64 ")",
		        createInfo != NULL ? createInfo->width : 0, createInfo != NULL ? createInfo->height : 0,
		        createInfo != NULL ? createInfo->format : 0, createInfo != NULL ? createInfo->sampleCount : 0,
		        createInfo != NULL ? createInfo->arraySize : 0,
		        createInfo != NULL ? createInfo->usageFlags : (XrSwapchainUsageFlags)0);
	}
	OXR_VERIFY_ARG_TYPE_AND_NOT_NULL(&log, createInfo, XR_TYPE_SWAPCHAIN_CREATE_INFO);
	OXR_VERIFY_ARG_NOT_NULL(&log, out_swapchain);

	// Save people from shooting themselves in the foot.
	OXR_VERIFY_ARG_NOT_ZERO(&log, createInfo->arraySize);
	OXR_VERIFY_ARG_NOT_ZERO(&log, createInfo->width);
	OXR_VERIFY_ARG_NOT_ZERO(&log, createInfo->height);

	const uint32_t max_dims = sess->compositor->info.max_texture_size;
	if (max_dims != 0) {
		if (createInfo->width > max_dims) {
			return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "(createInfo->width > %u) width too large",
			                 max_dims);
		}

		if (createInfo->height > max_dims) {
			return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
			                 "(createInfo->height > %u) height too large", max_dims);
		}
	}

	if (createInfo->faceCount != 1 && createInfo->faceCount != 6) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "faceCount must be 1 or 6");
	}

	// Short hand.
	struct oxr_instance *inst = sess->sys->inst;
	struct xrt_compositor_info *xc_info = &sess->compositor->info;
	struct xrt_system_compositor_info *xsysc_info = &sess->sys->xsysc->info;


	/*
	 * Usage flags.
	 */

	XrSwapchainUsageFlags flags = 0;
	flags |= XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
	flags |= XR_SWAPCHAIN_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
	flags |= XR_SWAPCHAIN_USAGE_UNORDERED_ACCESS_BIT;
	flags |= XR_SWAPCHAIN_USAGE_TRANSFER_SRC_BIT;
	flags |= XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
	flags |= XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
	flags |= XR_SWAPCHAIN_USAGE_MUTABLE_FORMAT_BIT;
	if (inst->extensions.MND_swapchain_usage_input_attachment_bit ||
	    inst->extensions.KHR_swapchain_usage_input_attachment_bit) {
		// aliased to XR_SWAPCHAIN_USAGE_INPUT_ATTACHMENT_BIT_MND
		flags |= XR_SWAPCHAIN_USAGE_INPUT_ATTACHMENT_BIT_KHR;
	}

	if ((createInfo->usageFlags & ~flags) != 0) {
		if (inst->quirks.no_usage_bit_validation_in_create_swapchain) {
			oxr_warn(&log, "(createInfo->usageFlags == 0x%04" PRIX64 ") contains invalid flags",
			         createInfo->usageFlags);
		} else {
			return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
			                 "(createInfo->usageFlags == 0x%04" PRIx64 ") contains invalid flags",
			                 createInfo->usageFlags);
		}
	}


	/*
	 * Format.
	 */

	bool format_supported = false;
	for (uint32_t i = 0; i < xc_info->format_count; i++) {
		if (xc_info->formats[i] == createInfo->format) {
			format_supported = true;
			break;
		}
	}

	if (!format_supported) {
		return oxr_error(&log, XR_ERROR_SWAPCHAIN_FORMAT_UNSUPPORTED,
		                 "(createInfo->format == 0x%04" PRIx64 ") is not supported", createInfo->format);
	}


	/*
	 * Format list.
	 */

#ifdef OXR_HAVE_KHR_vulkan_swapchain_format_list
	const XrVulkanSwapchainFormatListCreateInfoKHR *format_list = NULL;
	if (sess->sys->inst->extensions.KHR_vulkan_swapchain_format_list) {
		format_list = OXR_GET_INPUT_FROM_CHAIN(createInfo, XR_TYPE_VULKAN_SWAPCHAIN_FORMAT_LIST_CREATE_INFO_KHR,
		                                       XrVulkanSwapchainFormatListCreateInfoKHR);
	}

	if (format_list) {
		if ((createInfo->usageFlags & XR_SWAPCHAIN_USAGE_MUTABLE_FORMAT_BIT) == 0) {
			return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
			                 "(createInfo->usageFlags) passing in XrVulkanSwapchainFormatListCreateInfoKHR "
			                 "requires the XR_SWAPCHAIN_USAGE_MUTABLE_FORMAT_BIT bit set");
		}

		if (sess->gfx_ext != OXR_SESSION_GRAPHICS_EXT_VULKAN) {
			return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
			                 "XrVulkanSwapchainFormatListCreateInfoKHR used with non-Vulkan graphics API.");
		}
	}
#endif


	/*
	 * Sample count.
	 */

	if (createInfo->sampleCount == 0) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "(createInfo->sampleCount == 0) must not be zero");
	}

	assert(xsysc_info->view_type_count > 0);

	struct xrt_view_config view_config;
	if (xrt_syscomp_get_view_config(sess->sys->xsysc, xsysc_info->view_types[0], &view_config) != XRT_SUCCESS) {
		return oxr_error(&log, XR_ERROR_RUNTIME_FAILURE, "Unexpected error getting view configuration.");
	}

	// TODO Find the max of the views[0].max.sample_count limits.
	uint32_t max_sample_count = view_config.views[0].max.sample_count;

	if (createInfo->sampleCount > max_sample_count) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
		                 "(createInfo->sampleCount == %u) must not be larger then max (%u)",
		                 createInfo->sampleCount, max_sample_count);
	}


	/*
	 * Validation done.
	 */

	ret = sess->create_swapchain(&log, sess, createInfo, &sc);
	if (ret != XR_SUCCESS) {
		if (trace_index < 8) {
			oxr_log(&log, "Frame trace: xrCreateSwapchain returned %d", ret);
		}
		return ret;
	}

	*out_swapchain = oxr_swapchain_to_openxr(sc);

	ret = oxr_session_success_result(sess);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrCreateSwapchain returned %d", ret);
	}
	return ret;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrDestroySwapchain(XrSwapchain swapchain)
{
	OXR_TRACE_MARKER();

	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain, sc, "xrDestroySwapchain");

	return oxr_handle_destroy(&log, &sc->handle);
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrEnumerateSwapchainImages(XrSwapchain swapchain,
                               uint32_t imageCapacityInput,
                               uint32_t *imageCountOutput,
                               XrSwapchainImageBaseHeader *images)
{
	OXR_TRACE_MARKER();

	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain, sc, "xrEnumerateSwapchainImages");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sc->sess);
	unsigned int trace_index =
	    atomic_fetch_add_explicit(&g_enumerate_swapchain_images_trace_count, 1, memory_order_relaxed);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrEnumerateSwapchainImages entered (capacity=%u)", imageCapacityInput);
	}
	struct xrt_swapchain *xsc = sc->swapchain;

	if (imageCountOutput != NULL) {
		*imageCountOutput = xsc->image_count;
	}
	if (imageCapacityInput == 0) {
		if (trace_index < 8) {
			oxr_log(&log, "Frame trace: xrEnumerateSwapchainImages returned 0 (count=%u)", xsc->image_count);
		}
		return XR_SUCCESS;
	}
	if (imageCapacityInput < xsc->image_count) {
		return oxr_error(&log, XR_ERROR_SIZE_INSUFFICIENT, "(imageCapacityInput == %u)", imageCapacityInput);
	}

	XrResult ret = sc->enumerate_images(&log, sc, xsc->image_count, images);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrEnumerateSwapchainImages returned %d (count=%u)", ret, xsc->image_count);
	}
	return ret;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrAcquireSwapchainImage(XrSwapchain swapchain, const XrSwapchainImageAcquireInfo *acquireInfo, uint32_t *index)
{
	OXR_TRACE_MARKER();

	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain, sc, "xrAcquireSwapchainImage");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sc->sess);
	OXR_VERIFY_ARG_TYPE_CAN_BE_NULL(&log, acquireInfo, XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO);
	OXR_VERIFY_ARG_NOT_NULL(&log, index);

	unsigned int trace_index =
	    atomic_fetch_add_explicit(&g_acquire_swapchain_image_trace_count, 1, memory_order_relaxed);
	uint_fast64_t call_entry_ns = os_monotonic_get_ns();
	XrResult ret = sc->acquire_image(&log, sc, acquireInfo, index);
	uint_fast64_t call_return_ns = os_monotonic_get_ns();
	oxr_log(&log,
	        "Frame timing: api=xrAcquireSwapchainImage size=%ux%u array=%u images=%u"
	        " entry_ns=%" PRIuFAST64 " return_ns=%" PRIuFAST64 " duration_ms=%.3f result=%d",
	        sc->width, sc->height, sc->array_layer_count, sc->swapchain->image_count, call_entry_ns, call_return_ns,
	        (double)(call_return_ns - call_entry_ns) / 1000000.0, ret);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrAcquireSwapchainImage returned %d (index=%u)", ret,
		        ret == XR_SUCCESS ? *index : 0);
	}
	return ret;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrWaitSwapchainImage(XrSwapchain swapchain, const XrSwapchainImageWaitInfo *waitInfo)
{
	OXR_TRACE_MARKER();

	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain, sc, "xrWaitSwapchainImage");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sc->sess);
	OXR_VERIFY_ARG_TYPE_AND_NOT_NULL(&log, waitInfo, XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO);

	unsigned int trace_index =
	    atomic_fetch_add_explicit(&g_wait_swapchain_image_trace_count, 1, memory_order_relaxed);
	uint_fast64_t call_entry_ns = os_monotonic_get_ns();
	XrResult ret = sc->wait_image(&log, sc, waitInfo);
	uint_fast64_t call_return_ns = os_monotonic_get_ns();
	oxr_log(&log,
	        "Frame timing: api=xrWaitSwapchainImage size=%ux%u array=%u images=%u"
	        " entry_ns=%" PRIuFAST64 " return_ns=%" PRIuFAST64 " duration_ms=%.3f result=%d",
	        sc->width, sc->height, sc->array_layer_count, sc->swapchain->image_count, call_entry_ns, call_return_ns,
	        (double)(call_return_ns - call_entry_ns) / 1000000.0, ret);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrWaitSwapchainImage returned %d", ret);
	}
	return ret;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrReleaseSwapchainImage(XrSwapchain swapchain, const XrSwapchainImageReleaseInfo *releaseInfo)
{
	OXR_TRACE_MARKER();

	struct oxr_swapchain *sc;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain, sc, "xrReleaseSwapchainImage");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sc->sess);
	OXR_VERIFY_ARG_TYPE_CAN_BE_NULL(&log, releaseInfo, XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO);

	unsigned int trace_index =
	    atomic_fetch_add_explicit(&g_release_swapchain_image_trace_count, 1, memory_order_relaxed);
	uint_fast64_t call_entry_ns = os_monotonic_get_ns();
	XrResult ret = sc->release_image(&log, sc, releaseInfo);
	uint_fast64_t call_return_ns = os_monotonic_get_ns();
	oxr_log(&log,
	        "Frame timing: api=xrReleaseSwapchainImage size=%ux%u array=%u entry_ns=%" PRIuFAST64
	        " return_ns=%" PRIuFAST64 " duration_ms=%.3f result=%d",
	        sc->width, sc->height, sc->array_layer_count, call_entry_ns, call_return_ns,
	        (double)(call_return_ns - call_entry_ns) / 1000000.0, ret);
	if (trace_index < 8) {
		oxr_log(&log, "Frame trace: xrReleaseSwapchainImage returned %d", ret);
	}
	return ret;
}
