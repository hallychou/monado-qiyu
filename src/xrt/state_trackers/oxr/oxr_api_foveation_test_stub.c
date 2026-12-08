// Copyright 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Diagnostic-only no-op foveation extension shim for Qiyu debug builds.
 */

#include "oxr_objects.h"
#include "oxr_logger.h"
#include "oxr_api_funcs.h"
#include "oxr_api_verify.h"
#include "oxr_chain.h"
#include "oxr_handle_base.h"
#include "common/oxr_handle_cast.h"
#include "android/android_globals.h"
#include "android/android_load_class.h"

#ifdef OXR_HAVE_FB_swapchain_update_state_opengl_es
#include <GLES3/gl3.h>
#endif

#include <math.h>
#include <stdlib.h>

#ifdef OXR_HAVE_FB_foveation

static XrResult
apply_session_foveation(struct oxr_logger *log,
                        struct oxr_session *sess,
                        struct oxr_swapchain *updated_swapchain,
                        XrFoveationProfileFB updated_profile,
                        XrFoveationProfileFB excluded_profile)
{
	bool has_level = false;
	XrFoveationLevelFB level = XR_FOVEATION_LEVEL_NONE_FB;

	for (uint32_t i = 0; i < sess->handle.children.count; ++i) {
		struct oxr_handle_base *child = sess->handle.children.handles[i];
		if (child->debug != OXR_XR_DEBUG_SWAPCHAIN) {
			continue;
		}

		struct oxr_swapchain *swapchain = (struct oxr_swapchain *)child;
		XrFoveationProfileFB profile_handle = swapchain == updated_swapchain
		                                          ? updated_profile
		                                          : swapchain->foveation_profile;
		if (profile_handle == XR_NULL_HANDLE || profile_handle == excluded_profile) {
			continue;
		}

		struct oxr_foveation_profile_fb *profile =
		    XRT_CAST_OXR_HANDLE_TO_PTR(struct oxr_foveation_profile_fb *, profile_handle);
		if (has_level && level != profile->level) {
			return oxr_error(log, XR_ERROR_FEATURE_UNSUPPORTED,
			                 "Qiyu SDK supports one foveation level per session");
		}
		level = profile->level;
		has_level = true;
	}

	bool applied = false;
	if (!android_call_runtime_activity_int_boolean_method(
	        android_globals_get_vm(), android_globals_get_activity(),
	        "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap", "setQiyuFoveationLevel",
	        android_globals_get_activity(), (int)level, &applied) ||
	    !applied) {
		return oxr_error(log, XR_ERROR_RUNTIME_FAILURE, "Qiyu SDK failed to apply foveation level %d", level);
	}

	oxr_log(log, "Applied Qiyu SDK foveation level %d", level);
	return XR_SUCCESS;
}

static XrResult
foveation_profile_destroy(struct oxr_logger *log, struct oxr_handle_base *handle)
{
	(void)log;
	free(handle);
	return XR_SUCCESS;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrCreateFoveationProfileFB(XrSession session,
                               const XrFoveationProfileCreateInfoFB *createInfo,
                               XrFoveationProfileFB *profile_out)
{
	struct oxr_session *sess = NULL;
	struct oxr_logger log;
	OXR_VERIFY_SESSION_AND_INIT_LOG(&log, session, sess, "xrCreateFoveationProfileFB");
	OXR_VERIFY_SESSION_NOT_LOST(&log, sess);
	OXR_VERIFY_ARG_TYPE_AND_NOT_NULL(&log, createInfo, XR_TYPE_FOVEATION_PROFILE_CREATE_INFO_FB);
	OXR_VERIFY_ARG_NOT_NULL(&log, profile_out);
	OXR_VERIFY_EXTENSION(&log, sess->sys->inst, FB_foveation);

	const XrFoveationLevelProfileCreateInfoFB *level_info = NULL;
#ifdef OXR_HAVE_FB_foveation_configuration
	level_info = OXR_GET_INPUT_FROM_CHAIN(createInfo->next, XR_TYPE_FOVEATION_LEVEL_PROFILE_CREATE_INFO_FB,
	                                      XrFoveationLevelProfileCreateInfoFB);
	if (level_info == NULL) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE,
		                 "XrFoveationLevelProfileCreateInfoFB is required");
	}
	OXR_VERIFY_EXTENSION(&log, sess->sys->inst, FB_foveation_configuration);
	if (level_info->level < XR_FOVEATION_LEVEL_NONE_FB || level_info->level > XR_FOVEATION_LEVEL_HIGH_FB) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Invalid foveation level %d", level_info->level);
	}
	if (level_info->dynamic != XR_FOVEATION_DYNAMIC_DISABLED_FB &&
	    level_info->dynamic != XR_FOVEATION_DYNAMIC_LEVEL_ENABLED_FB) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Invalid foveation dynamic mode %d",
		                 level_info->dynamic);
	}
	if (!isfinite(level_info->verticalOffset)) {
		return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Foveation verticalOffset must be finite");
	}
	if (level_info->verticalOffset != 0.0f) {
		return oxr_error(&log, XR_ERROR_FEATURE_UNSUPPORTED,
		                 "Qiyu SDK foveation presets do not support verticalOffset");
	}
#else
	return oxr_error(&log, XR_ERROR_FEATURE_UNSUPPORTED,
	                 "Qiyu foveation requires XR_FB_foveation_configuration");
#endif

	struct oxr_foveation_profile_fb *profile = NULL;
	XrResult ret = OXR_ALLOCATE_HANDLE(&log, profile, OXR_XR_DEBUG_FOVEATION_PROFILE,
	                                  foveation_profile_destroy, &sess->handle);
	if (ret != XR_SUCCESS) {
		return ret;
	}

	profile->sess = sess;
	profile->level = level_info->level;
	profile->dynamic = level_info->dynamic;
	profile->vertical_offset = level_info->verticalOffset;
	*profile_out = oxr_foveation_profile_fb_to_openxr(profile);
	oxr_log(&log, "Created Qiyu foveation profile: level=%d dynamic=%d",
	        profile->level, profile->dynamic);
	if (profile->dynamic == XR_FOVEATION_DYNAMIC_LEVEL_ENABLED_FB) {
		oxr_log(&log, "Qiyu SDK applies the requested level as a fixed preset; dynamic adjustment is unavailable");
	}
	return XR_SUCCESS;
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrDestroyFoveationProfileFB(XrFoveationProfileFB profile_handle)
{
	struct oxr_foveation_profile_fb *profile = NULL;
	struct oxr_logger log;
	OXR_VERIFY_FOVEATION_PROFILE_AND_INIT_LOG(&log, profile_handle, profile, "xrDestroyFoveationProfileFB");
	OXR_VERIFY_SESSION_NOT_LOST(&log, profile->sess);

	bool is_referenced = false;
	for (uint32_t i = 0; i < profile->sess->handle.children.count; ++i) {
		struct oxr_handle_base *child = profile->sess->handle.children.handles[i];
		if (child->debug == OXR_XR_DEBUG_SWAPCHAIN) {
			struct oxr_swapchain *swapchain = (struct oxr_swapchain *)child;
			if (swapchain->foveation_profile == profile_handle) {
				is_referenced = true;
			}
		}
	}
	if (is_referenced) {
		XrResult ret = apply_session_foveation(&log, profile->sess, NULL, XR_NULL_HANDLE, profile_handle);
		if (ret != XR_SUCCESS) {
			return ret;
		}
		for (uint32_t i = 0; i < profile->sess->handle.children.count; ++i) {
			struct oxr_handle_base *child = profile->sess->handle.children.handles[i];
			if (child->debug == OXR_XR_DEBUG_SWAPCHAIN) {
				struct oxr_swapchain *swapchain = (struct oxr_swapchain *)child;
				if (swapchain->foveation_profile == profile_handle) {
					swapchain->foveation_profile = XR_NULL_HANDLE;
					swapchain->foveation_flags = 0;
				}
			}
		}
	}

	return oxr_handle_destroy(&log, &profile->handle);
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrUpdateSwapchainFB(XrSwapchain swapchain_handle, const XrSwapchainStateBaseHeaderFB *state)
{
	struct oxr_swapchain *swapchain = NULL;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain_handle, swapchain, "xrUpdateSwapchainFB");
	OXR_VERIFY_SESSION_NOT_LOST(&log, swapchain->sess);
	OXR_VERIFY_EXTENSION(&log, swapchain->sess->sys->inst, FB_swapchain_update_state);
	OXR_VERIFY_ARG_NOT_NULL(&log, state);

	switch (state->type) {
	case XR_TYPE_SWAPCHAIN_STATE_FOVEATION_FB: {
		const XrSwapchainStateFoveationFB *foveation_state = (const XrSwapchainStateFoveationFB *)state;
		if (foveation_state->profile != XR_NULL_HANDLE) {
			struct oxr_foveation_profile_fb *profile = NULL;
			OXR_VERIFY_FOVEATION_PROFILE_AND_INIT_LOG(&log, foveation_state->profile, profile,
			                                          "xrUpdateSwapchainFB");
			if (profile->sess != swapchain->sess) {
				return oxr_error(&log, XR_ERROR_HANDLE_INVALID, "Foveation profile belongs to a different session");
			}
		}

		XrResult ret =
		    apply_session_foveation(&log, swapchain->sess, swapchain, foveation_state->profile, XR_NULL_HANDLE);
		if (ret != XR_SUCCESS) {
			return ret;
		}
		swapchain->foveation_flags = foveation_state->flags;
		swapchain->foveation_profile = foveation_state->profile;
		return XR_SUCCESS;
	}
#ifdef OXR_HAVE_FB_swapchain_update_state_opengl_es
	case XR_TYPE_SWAPCHAIN_STATE_SAMPLER_OPENGL_ES_FB: {
		const XrSwapchainStateSamplerOpenGLESFB *sampler_state =
		    (const XrSwapchainStateSamplerOpenGLESFB *)state;
		swapchain->sampler_state = *sampler_state;
		swapchain->sampler_state.next = NULL;
		swapchain->sampler_state_initialized = true;
		oxr_log(&log, "Diagnostic foveation shim: accepted GLES sampler update; rendering is unchanged");
		return XR_SUCCESS;
	}
#endif
	default: return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Unsupported swapchain state type %d", state->type);
	}
}

XRAPI_ATTR XrResult XRAPI_CALL
oxr_xrGetSwapchainStateFB(XrSwapchain swapchain_handle, XrSwapchainStateBaseHeaderFB *state)
{
	struct oxr_swapchain *swapchain = NULL;
	struct oxr_logger log;
	OXR_VERIFY_SWAPCHAIN_AND_INIT_LOG(&log, swapchain_handle, swapchain, "xrGetSwapchainStateFB");
	OXR_VERIFY_SESSION_NOT_LOST(&log, swapchain->sess);
	OXR_VERIFY_EXTENSION(&log, swapchain->sess->sys->inst, FB_swapchain_update_state);
	OXR_VERIFY_ARG_NOT_NULL(&log, state);

	switch (state->type) {
	case XR_TYPE_SWAPCHAIN_STATE_FOVEATION_FB: {
		XrSwapchainStateFoveationFB *foveation_state = (XrSwapchainStateFoveationFB *)state;
		foveation_state->flags = swapchain->foveation_flags;
		foveation_state->profile = swapchain->foveation_profile;
		return XR_SUCCESS;
	}
#ifdef OXR_HAVE_FB_swapchain_update_state_opengl_es
	case XR_TYPE_SWAPCHAIN_STATE_SAMPLER_OPENGL_ES_FB: {
		XrSwapchainStateSamplerOpenGLESFB *sampler_state = (XrSwapchainStateSamplerOpenGLESFB *)state;
		if (swapchain->sampler_state_initialized) {
			*sampler_state = swapchain->sampler_state;
			sampler_state->next = state->next;
		} else {
			sampler_state->minFilter = GL_LINEAR;
			sampler_state->magFilter = GL_LINEAR;
			sampler_state->wrapModeS = GL_CLAMP_TO_EDGE;
			sampler_state->wrapModeT = GL_CLAMP_TO_EDGE;
			sampler_state->swizzleRed = GL_RED;
			sampler_state->swizzleGreen = GL_GREEN;
			sampler_state->swizzleBlue = GL_BLUE;
			sampler_state->swizzleAlpha = GL_ALPHA;
			sampler_state->maxAnisotropy = 1.0f;
			sampler_state->borderColor = (XrColor4f){0.0f, 0.0f, 0.0f, 0.0f};
		}
		return XR_SUCCESS;
	}
#endif
	default: return oxr_error(&log, XR_ERROR_VALIDATION_FAILURE, "Unsupported swapchain state type %d", state->type);
	}
}

#endif // OXR_HAVE_FB_foveation
