// Copyright 2020, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Implementation of native code for Android custom surface.
 * @author Rylie Pavlik <rylie.pavlik@collabora.com>
 * @author Lubosz Sarnecki <lubosz.sarnecki@collabora.com>
 * @ingroup aux_android
 */

#include "android_custom_surface.h"
#include "android_globals.h"
#include "android_load_class.hpp"

#include "xrt/xrt_config_android.h"
#include "util/u_logging.h"

#include "wrap/android.content.h"
#include "wrap/android.hardware.display.h"
#include "wrap/android.provider.h"
#include "wrap/android.view.h"
#include "wrap/android.graphics.h"
#include "org.freedesktop.monado.auxiliary.hpp"

#include <android/native_window_jni.h>

#include <jni.h>

#include <cstdint>
#include <mutex>
#include <vector>

using wrap::android::content::Context;
using wrap::android::graphics::PixelFormat;
using wrap::android::hardware::display::DisplayManager;
using wrap::android::provider::Settings;
using wrap::android::view::Display;
using wrap::android::view::SurfaceHolder;
using wrap::android::view::WindowManager_LayoutParams;
using wrap::org::freedesktop::monado::auxiliary::MonadoView;
using xrt::auxiliary::android::loadClassFromRuntimeApk;

struct android_custom_surface
{
	explicit android_custom_surface();
	~android_custom_surface();

	MonadoView monadoView{};
	jni::Class monadoViewClass{};
	std::mutex lifecycle_callback_mutex;
	void *lifecycle_callback_userdata = nullptr;
	android_custom_surface_created_callback created_callback = nullptr;
	android_custom_surface_destroyed_callback destroyed_callback = nullptr;
};

namespace {

std::mutex g_monado_view_registration_mutex;
std::vector<jweak> g_registered_monado_view_classes;

void
native_surface_created(JNIEnv *env, jclass, jlong native_pointer, jobject surface)
{
	if (native_pointer == 0 || surface == nullptr) {
		return;
	}

	ANativeWindow *window = ANativeWindow_fromSurface(env, surface);
	if (window == nullptr) {
		U_LOG_E("Could not get ANativeWindow from the recreated MonadoView surface");
		return;
	}

	auto *custom_surface = reinterpret_cast<android_custom_surface *>(static_cast<uintptr_t>(native_pointer));
	android_custom_surface_notify_created(custom_surface, window);
	ANativeWindow_release(window);
}

void
native_surface_destroyed(JNIEnv *, jclass, jlong native_pointer)
{
	if (native_pointer == 0) {
		return;
	}

	auto *custom_surface = reinterpret_cast<android_custom_surface *>(static_cast<uintptr_t>(native_pointer));
	android_custom_surface_notify_destroyed(custom_surface);
}

bool
register_monado_view_lifecycle_natives(JNIEnv *env, jclass clazz)
{
	std::lock_guard<std::mutex> lock(g_monado_view_registration_mutex);
	for (auto it = g_registered_monado_view_classes.begin(); it != g_registered_monado_view_classes.end();) {
		if (env->IsSameObject(*it, nullptr) == JNI_TRUE) {
			env->DeleteWeakGlobalRef(*it);
			it = g_registered_monado_view_classes.erase(it);
			continue;
		}
		if (env->IsSameObject(clazz, *it) == JNI_TRUE) {
			return true;
		}
		++it;
	}

	JNINativeMethod methods[] = {
	    {const_cast<char *>("nativeSurfaceCreated"), const_cast<char *>("(JLandroid/view/Surface;)V"),
	     reinterpret_cast<void *>(native_surface_created)},
	    {const_cast<char *>("nativeSurfaceDestroyed"), const_cast<char *>("(J)V"),
	     reinterpret_cast<void *>(native_surface_destroyed)},
	};
	if (env->RegisterNatives(clazz, methods, sizeof(methods) / sizeof(methods[0])) != JNI_OK ||
	    env->ExceptionCheck()) {
		env->ExceptionClear();
		U_LOG_E("Could not register MonadoView surface lifecycle callbacks");
		return false;
	}

	jweak weak_class = env->NewWeakGlobalRef(clazz);
	if (weak_class == nullptr || env->ExceptionCheck()) {
		env->ExceptionClear();
		U_LOG_E("Could not retain the MonadoView class for lifecycle callback registration");
		return false;
	}
	g_registered_monado_view_classes.push_back(weak_class);
	return true;
}

} // namespace


android_custom_surface::android_custom_surface() {}

android_custom_surface::~android_custom_surface()
{
	// Tell Java that native code is done with this.
	try {
		MonadoView::removeFromWindow(monadoView);
		if (!monadoView.isNull()) {
			monadoView.markAsDiscardedByNative();
		}
	} catch (std::exception const &e) {
		// Must catch and ignore any exceptions in the destructor!
		U_LOG_E("Failure while marking MonadoView as discarded: %s", e.what());
	}
}

struct android_custom_surface *
android_custom_surface_async_start(
    struct _JavaVM *vm, void *context, int32_t display_id, const char *surface_title, int32_t preferred_display_mode_id)
{
	jni::init(vm);
	try {
		auto clazz = loadClassFromRuntimeApk((jobject)context, MonadoView::getFullyQualifiedTypeName());
		if (clazz.isNull()) {
			U_LOG_E("Could not load class '%s' from package '%s'", MonadoView::getFullyQualifiedTypeName(),
			        XRT_ANDROID_PACKAGE);
			return nullptr;
		}

		// Teach the wrapper our class before we start to use it.
		MonadoView::staticInitClass((jclass)clazz.object().getHandle());
		JNIEnv *env = jni::env();
		if (env == nullptr ||
		    !register_monado_view_lifecycle_natives(env, (jclass)clazz.object().getHandle())) {
			return nullptr;
		}
		std::unique_ptr<android_custom_surface> ret = std::make_unique<android_custom_surface>();

		// the 0 is to avoid this being considered "temporary" and to
		// create a global ref.
		ret->monadoViewClass = jni::Class((jclass)clazz.object().getHandle(), 0);

		if (ret->monadoViewClass.isNull()) {
			U_LOG_E("monadoViewClass was null");
			return nullptr;
		}

		std::string clazz_name = ret->monadoViewClass.getName();
		if (clazz_name != MonadoView::getFullyQualifiedTypeName()) {
			U_LOG_E("Unexpected class name: %s", clazz_name.c_str());
			return nullptr;
		}

		Context ctx = Context((jobject)context);
		Context displayContext;
		int32_t type = 0;
		// Not focusable
		int32_t flags =
		    WindowManager_LayoutParams::FLAG_FULLSCREEN() | WindowManager_LayoutParams::FLAG_NOT_FOCUSABLE();

		if (android_globals_is_instance_of_activity(android_globals_get_vm(), context)) {
			displayContext = ctx;
			type = WindowManager_LayoutParams::TYPE_APPLICATION();
		} else {
			// Out of process mode, determine which display should be used.
			DisplayManager dm = DisplayManager(ctx.getSystemService(Context::DISPLAY_SERVICE()));
			Display display = dm.getDisplay(display_id);
			displayContext = ctx.createDisplayContext(display);
			type = WindowManager_LayoutParams::TYPE_APPLICATION_OVERLAY();
		}

		int32_t width = 0;
		int32_t height = 0;
		if (preferred_display_mode_id < 0) {
			preferred_display_mode_id = 0;
		} else if (preferred_display_mode_id > 0) {
			// Preferred display mode ID of 0 is used to indicate no preference in the layout params.
			// Display mode id is either 0-based or 1-based depending on the API
			width = MonadoView::getDisplayModeIdWidth(displayContext, display_id,
			                                          preferred_display_mode_id - 1);
			height = MonadoView::getDisplayModeIdHeight(displayContext, display_id,
			                                            preferred_display_mode_id - 1);
			if ((width == 0) || (height == 0)) {
				U_LOG_W("Invalid preferred display mode id %d. Use default", preferred_display_mode_id);
				preferred_display_mode_id = 0;
			} else {
				U_LOG_D("Setting mode id %d, width=%d, height=%d", preferred_display_mode_id, width,
				        height);
			}
		}

		auto lp = [&] {
			if (preferred_display_mode_id > 0) {
				// When specifying a preferred mode id, need to explicitly set the width/height as well
				return WindowManager_LayoutParams::construct(width, height, type, flags,
				                                             PixelFormat::OPAQUE());
			} else {
				return WindowManager_LayoutParams::construct(type, flags);
			}
		}();
		lp.setTitle(surface_title);
		ret->monadoView = MonadoView::attachToWindow(displayContext, ret.get(), lp);
		lp.object().set("preferredDisplayModeId", preferred_display_mode_id);

		return ret.release();
	} catch (std::exception const &e) {
		U_LOG_E(
		    "Could not start attaching our custom surface to activity: "
		    "%s",
		    e.what());
		return nullptr;
	}
}

void
android_custom_surface_destroy(struct android_custom_surface **ptr_custom_surface)
{
	if (ptr_custom_surface == NULL) {
		return;
	}
	struct android_custom_surface *custom_surface = *ptr_custom_surface;
	if (custom_surface == NULL) {
		return;
	}
	delete custom_surface;
	*ptr_custom_surface = NULL;
}

ANativeWindow *
android_custom_surface_wait_get_surface(struct android_custom_surface *custom_surface, uint64_t timeout_ms)
{
	SurfaceHolder surfaceHolder{};
	try {
		surfaceHolder = custom_surface->monadoView.waitGetSurfaceHolder(timeout_ms);

	} catch (std::exception const &e) {
		// do nothing right now.
		U_LOG_E(
		    "Could not wait for our custom surface: "
		    "%s",
		    e.what());
		return nullptr;
	}

	if (surfaceHolder.isNull()) {
		return nullptr;
	}
	auto surf = surfaceHolder.getSurface();
	if (surf.isNull()) {
		return nullptr;
	}
	return ANativeWindow_fromSurface(jni::env(), surf.object().makeLocalReference());
}

void
android_custom_surface_set_lifecycle_callbacks(
    struct android_custom_surface *custom_surface,
    void *userdata,
    android_custom_surface_created_callback created_callback,
    android_custom_surface_destroyed_callback destroyed_callback)
{
	if (custom_surface == nullptr) {
		return;
	}
	std::lock_guard<std::mutex> lock(custom_surface->lifecycle_callback_mutex);
	custom_surface->lifecycle_callback_userdata = userdata;
	custom_surface->created_callback = created_callback;
	custom_surface->destroyed_callback = destroyed_callback;
}

void
android_custom_surface_notify_created(struct android_custom_surface *custom_surface, ANativeWindow *window)
{
	if (custom_surface == nullptr || window == nullptr) {
		return;
	}
	android_custom_surface_created_callback callback = nullptr;
	void *userdata = nullptr;
	{
		std::lock_guard<std::mutex> lock(custom_surface->lifecycle_callback_mutex);
		callback = custom_surface->created_callback;
		userdata = custom_surface->lifecycle_callback_userdata;
	}
	if (callback != nullptr) {
		callback(userdata, window);
	}
}

void
android_custom_surface_notify_destroyed(struct android_custom_surface *custom_surface)
{
	if (custom_surface == nullptr) {
		return;
	}
	android_custom_surface_destroyed_callback callback = nullptr;
	void *userdata = nullptr;
	{
		std::lock_guard<std::mutex> lock(custom_surface->lifecycle_callback_mutex);
		callback = custom_surface->destroyed_callback;
		userdata = custom_surface->lifecycle_callback_userdata;
	}
	if (callback != nullptr) {
		callback(userdata);
	}
}

bool
android_custom_surface_get_display_metrics(struct _JavaVM *vm,
                                           void *context,
                                           struct xrt_android_display_metrics *out_metrics)
{
	jni::init(vm);

	try {
		auto clazz = loadClassFromRuntimeApk((jobject)context, MonadoView::getFullyQualifiedTypeName());
		if (clazz.isNull()) {
			U_LOG_E("Could not load class '%s' from package '%s'", MonadoView::getFullyQualifiedTypeName(),
			        XRT_ANDROID_PACKAGE);
			return false;
		}

		// Teach the wrapper our class before we start to use it.
		MonadoView::staticInitClass((jclass)clazz.object().getHandle());

		jni::Object displayMetrics = MonadoView::getDisplayMetrics(Context((jobject)context));
		//! @todo implement non-deprecated codepath for api 30+
		float displayRefreshRate = MonadoView::getDisplayRefreshRate(Context((jobject)context));
		if (displayRefreshRate == 0.0) {
			U_LOG_W("Could not get refresh rate, returning 60hz");
			displayRefreshRate = 60.0f;
		}
		std::vector<float> supported_refresh_rates =
		    MonadoView::getSupportedRefreshRates(Context((jobject)context));

		struct xrt_android_display_metrics metrics = {
		    .width_pixels = displayMetrics.get<int>("widthPixels"),
		    .height_pixels = displayMetrics.get<int>("heightPixels"),
		    .density_dpi = displayMetrics.get<int>("densityDpi"),
		    .density = displayMetrics.get<float>("density"),
		    .scaled_density = displayMetrics.get<float>("scaledDensity"),
		    .xdpi = displayMetrics.get<float>("xdpi"),
		    .ydpi = displayMetrics.get<float>("ydpi"),
		    .refresh_rate = displayRefreshRate,
		    .refresh_rates = {},
		    .refresh_rate_count = (uint32_t)supported_refresh_rates.size(),
		};
		for (int i = 0; i < (int)metrics.refresh_rate_count; ++i) {
			metrics.refresh_rates[i] = supported_refresh_rates[i];
		}

		*out_metrics = metrics;

		return true;
	} catch (std::exception const &e) {
		U_LOG_E("Could not get display metrics: %s", e.what());
		return false;
	}
}

bool
android_custom_surface_can_draw_overlays(struct _JavaVM *vm, void *context)
{
	jni::init(vm);
	return Settings::canDrawOverlays(Context{(jobject)context});
}

float
android_custom_surface_get_display_refresh_rate(struct _JavaVM *vm, void *context)
{
	jni::init(vm);
	try {
		auto clazz = loadClassFromRuntimeApk((jobject)context, MonadoView::getFullyQualifiedTypeName());
		if (clazz.isNull()) {
			U_LOG_E("Could not load class '%s' from package '%s'", MonadoView::getFullyQualifiedTypeName(),
			        XRT_ANDROID_PACKAGE);
			return 0;
		}

		// Teach the wrapper our class before we start to use it.
		MonadoView::staticInitClass((jclass)clazz.object().getHandle());

		return MonadoView::getDisplayRefreshRate(Context((jobject)context));
	} catch (std::exception const &e) {
		U_LOG_E("Could not get display refresh rate: %s", e.what());
		return 0;
	}
}
