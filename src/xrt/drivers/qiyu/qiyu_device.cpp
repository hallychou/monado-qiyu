// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#include "qiyu_interface.h"

#include <string.h>
#include <vector>

#include "QiyuApi.h"

#include "android/android_globals.h"
#include "android/android_load_class.h"
#include "os/os_time.h"
#include "util/u_device.h"
#include "util/u_distortion_mesh.h"
#include "util/u_logging.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_tracking.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <system_error>
#include <thread>

namespace {

constexpr size_t kSnapshotCount = 16;

struct FrameSnapshot
{
	int64_t frame_id = -1;
	int64_t display_time_ns = 0;
	float prediction_ms = 0.0f;
	qiyu_HeadPoseState head_pose{};
};

struct Runtime
{
	std::mutex mutex;
	std::condition_variable condition;
	std::array<FrameSnapshot, kSnapshotCount> snapshots{};
	qiyu_DeviceInfo device_info{};
	JavaVM *vm = nullptr;
	jclass java_class = nullptr;
	jmethodID get_device_info_method = nullptr;
	jmethodID predict_display_time_method = nullptr;
	jmethodID predict_head_pose_method = nullptr;
	jmethodID get_controller_data_method = nullptr;
	jmethodID start_vr_method = nullptr;
	jmethodID end_vr_method = nullptr;
	jmethodID release_method = nullptr;
	std::thread submit_thread;
	size_t snapshot_index = 0;
	uint32_t device_count = 0;
	bool initialized = false;
	bool stop_requested = false;
	bool start_complete = false;
	bool start_succeeded = false;
};

Runtime g_runtime;

class ScopedJNIEnv
{
public:
	explicit ScopedJNIEnv(JavaVM *vm) : vm_(vm)
	{
		if (vm_ == nullptr) {
			return;
		}
		const jint result = vm_->GetEnv(reinterpret_cast<void **>(&env_), JNI_VERSION_1_6);
		if (result == JNI_EDETACHED) {
			if (vm_->AttachCurrentThread(&env_, nullptr) == JNI_OK) {
				attached_ = true;
			} else {
				env_ = nullptr;
			}
		} else if (result != JNI_OK) {
			env_ = nullptr;
		}
	}

	~ScopedJNIEnv()
	{
		if (attached_) {
			vm_->DetachCurrentThread();
		}
	}

	JNIEnv *get() const
	{
		return env_;
	}

private:
	JavaVM *vm_ = nullptr;
	JNIEnv *env_ = nullptr;
	bool attached_ = false;
};

struct QiyuHmd
{
	xrt_device base;
};

struct QiyuController
{
	xrt_device base;
	qiyu_ControllerData data{};
	bool left = false;
};

void
pose_from_qiyu(const qiyu_HeadPose &source, xrt_pose &out)
{
	out.orientation = {source.rotation.x, source.rotation.y, source.rotation.z, source.rotation.w};
	out.position = {source.position.x, source.position.y, source.position.z};
}

bool
load_qiyu_sdk_jni(JavaVM *vm, jobject activity)
{
	bool initialized = false;
	if (!android_call_runtime_activity_boolean_method(
	        vm, activity, "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap", "initializeQiyuSdk",
	        activity, &initialized)) {
		return false;
	}
	return initialized;
}

bool
check_jni_result(JNIEnv *env, const char *operation)
{
	if (env == nullptr || !env->ExceptionCheck()) {
		return env != nullptr;
	}
	env->ExceptionDescribe();
	env->ExceptionClear();
	U_LOG_E("Java exception while calling Qiyu bridge method %s", operation);
	return false;
}

bool
cache_bridge_methods(JNIEnv *env)
{
	g_runtime.java_class = android_get_activity_class(
	    g_runtime.vm, android_globals_get_activity(), "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap");
	if (g_runtime.java_class == nullptr) {
		return false;
	}

	struct Method
	{
		const char *name;
		const char *signature;
		jmethodID *id;
	};
	Method methods[] = {
	    {"nativeGetDeviceInfo", "([I[F)Z", &g_runtime.get_device_info_method},
	    {"nativePredictDisplayTime", "()F", &g_runtime.predict_display_time_method},
	    {"nativePredictHeadPose", "(F[F[J)Z", &g_runtime.predict_head_pose_method},
	    {"nativeGetControllerData", "([F[I)Z", &g_runtime.get_controller_data_method},
	    {"nativeStartVR", "(J)Z", &g_runtime.start_vr_method},
	    {"nativeEndVR", "()Z", &g_runtime.end_vr_method},
	    {"nativeRelease", "()Z", &g_runtime.release_method},
	};
	for (const Method &method : methods) {
		*method.id = env->GetStaticMethodID(g_runtime.java_class, method.name, method.signature);
		const bool no_exception = check_jni_result(env, method.name);
		if (*method.id == nullptr || !no_exception) {
			U_LOG_E("Could not find Qiyu bridge method %s", method.name);
			return false;
		}
	}
	return true;
}

bool
get_device_info(JNIEnv *env, qiyu_DeviceInfo *out_info)
{
	jintArray dimensions = env->NewIntArray(2);
	jfloatArray frusta = env->NewFloatArray(10);
	if (dimensions == nullptr || frusta == nullptr || !check_jni_result(env, "allocate device info")) {
		if (dimensions != nullptr) {
			env->DeleteLocalRef(dimensions);
		}
		if (frusta != nullptr) {
			env->DeleteLocalRef(frusta);
		}
		return false;
	}
	const jboolean result =
	    env->CallStaticBooleanMethod(g_runtime.java_class, g_runtime.get_device_info_method, dimensions, frusta);
	const bool no_exception = check_jni_result(env, "nativeGetDeviceInfo");
	bool success = result == JNI_TRUE && no_exception;
	if (success) {
		jint dims[2]{};
		jfloat values[10]{};
		env->GetIntArrayRegion(dimensions, 0, 2, dims);
		env->GetFloatArrayRegion(frusta, 0, 10, values);
		success = check_jni_result(env, "read device info");
		if (success) {
			*out_info = {};
			out_info->iEyeTargetWidth = dims[0];
			out_info->iEyeTargetHeight = dims[1];
			qiyu_ViewFrustum *eyes[] = {&out_info->frustumLeftEye, &out_info->frustumRightEye};
			for (int i = 0; i < 2; ++i) {
				const int offset = i * 5;
				eyes[i]->left = values[offset];
				eyes[i]->right = values[offset + 1];
				eyes[i]->top = values[offset + 2];
				eyes[i]->bottom = values[offset + 3];
				eyes[i]->near = values[offset + 4];
			}
		}
	}
	env->DeleteLocalRef(dimensions);
	env->DeleteLocalRef(frusta);
	return success;
}

float
predict_display_time(JNIEnv *env)
{
	const jfloat prediction = env->CallStaticFloatMethod(g_runtime.java_class, g_runtime.predict_display_time_method);
	if (!check_jni_result(env, "nativePredictDisplayTime")) {
		return -1.0f;
	}
	return prediction;
}

bool
predict_head_pose(JNIEnv *env, float prediction_ms, qiyu_HeadPoseState *out_state)
{
	jfloatArray pose = env->NewFloatArray(7);
	jlongArray metadata = env->NewLongArray(4);
	if (pose == nullptr || metadata == nullptr || !check_jni_result(env, "allocate predicted pose")) {
		if (pose != nullptr) {
			env->DeleteLocalRef(pose);
		}
		if (metadata != nullptr) {
			env->DeleteLocalRef(metadata);
		}
		return false;
	}
	const jboolean result = env->CallStaticBooleanMethod(
	    g_runtime.java_class, g_runtime.predict_head_pose_method, static_cast<jfloat>(prediction_ms), pose, metadata);
	const bool no_exception = check_jni_result(env, "nativePredictHeadPose");
	bool success = result == JNI_TRUE && no_exception;
	if (success) {
		jfloat values[7]{};
		jlong timestamps[4]{};
		env->GetFloatArrayRegion(pose, 0, 7, values);
		env->GetLongArrayRegion(metadata, 0, 4, timestamps);
		success = check_jni_result(env, "read predicted pose");
		if (success) {
			*out_state = {};
			out_state->pose.position = {values[0], values[1], values[2]};
			out_state->pose.rotation = {values[3], values[4], values[5], values[6]};
			out_state->poseStatus = static_cast<int32_t>(timestamps[0]);
			out_state->poseTimeStampNs = static_cast<uint64_t>(timestamps[1]);
			out_state->poseFetchTimeNs = static_cast<uint64_t>(timestamps[2]);
			out_state->expectedDisplayTimeNs = static_cast<uint64_t>(timestamps[3]);
		}
	}
	env->DeleteLocalRef(pose);
	env->DeleteLocalRef(metadata);
	return success;
}

bool
get_controller_data(JNIEnv *env, qiyu_ControllerData *left, qiyu_ControllerData *right)
{
	jfloatArray values = env->NewFloatArray(34);
	jintArray states = env->NewIntArray(6);
	if (values == nullptr || states == nullptr || !check_jni_result(env, "allocate controller data")) {
		if (values != nullptr) {
			env->DeleteLocalRef(values);
		}
		if (states != nullptr) {
			env->DeleteLocalRef(states);
		}
		return false;
	}
	const jboolean result =
	    env->CallStaticBooleanMethod(g_runtime.java_class, g_runtime.get_controller_data_method, values, states);
	const bool no_exception = check_jni_result(env, "nativeGetControllerData");
	bool success = result == JNI_TRUE && no_exception;
	if (success) {
		jfloat floats[34]{};
		jint ints[6]{};
		env->GetFloatArrayRegion(values, 0, 34, floats);
		env->GetIntArrayRegion(states, 0, 6, ints);
		success = check_jni_result(env, "read controller data");
		if (success) {
			qiyu_ControllerData *controllers[] = {left, right};
			for (int i = 0; i < 2; ++i) {
				qiyu_ControllerData &controller = *controllers[i];
				const int offset = i * 17;
				controller = {};
				controller.isConnect = ints[i * 3];
				controller.button = ints[i * 3 + 1];
				controller.buttonTouch = ints[i * 3 + 2];
				controller.triggerForce = floats[offset];
				controller.gripForce = floats[offset + 1];
				controller.joyStickPos = {floats[offset + 2], floats[offset + 3]};
				controller.position = {floats[offset + 4], floats[offset + 5], floats[offset + 6]};
				controller.rotation = {floats[offset + 7], floats[offset + 8], floats[offset + 9],
				                       floats[offset + 10]};
				controller.velocity = {floats[offset + 11], floats[offset + 12], floats[offset + 13]};
				controller.angVelocity = {floats[offset + 14], floats[offset + 15], floats[offset + 16]};
			}
		}
	}
	env->DeleteLocalRef(values);
	env->DeleteLocalRef(states);
	return success;
}

bool
call_boolean_method(JNIEnv *env, jmethodID method, const char *name, jlong argument = 0, bool with_argument = false)
{
	const jboolean result = with_argument
	                           ? env->CallStaticBooleanMethod(g_runtime.java_class, method, argument)
	                           : env->CallStaticBooleanMethod(g_runtime.java_class, method);
	const bool no_exception = check_jni_result(env, name);
	return result == JNI_TRUE && no_exception;
}

bool
runtime_initialize()
{
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	if (g_runtime.initialized) {
		return true;
	}

	JavaVM *vm = android_globals_get_vm();
	jobject activity = static_cast<jobject>(android_globals_get_activity());
	if (vm == nullptr || activity == nullptr) {
		U_LOG_E("Could not load Qiyu SDK Java integration");
		return false;
	}
	if (!load_qiyu_sdk_jni(vm, activity)) {
		U_LOG_E("Qiyu SDK initialization failed");
		return false;
	}

	g_runtime.vm = vm;
	ScopedJNIEnv scoped_env(vm);
	JNIEnv *env = scoped_env.get();
	if (env == nullptr) {
		U_LOG_E("Could not attach to Java VM while initializing Qiyu");
		return false;
	}
	if (!cache_bridge_methods(env)) {
		return false;
	}
	g_runtime.snapshots = {};
	g_runtime.snapshot_index = 0;
	if (!get_device_info(env, &g_runtime.device_info)) {
		U_LOG_E("Could not read Qiyu device information");
		return false;
	}
	g_runtime.initialized = true;
	return true;
}

void
qiyu_worker(ANativeWindow *window)
{
	EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
	EGLSurface surface = EGL_NO_SURFACE;
	EGLContext context = EGL_NO_CONTEXT;
	bool started = false;

	if (display != EGL_NO_DISPLAY && eglInitialize(display, nullptr, nullptr) == EGL_TRUE) {
		const EGLint config_attributes[] = {
		    EGL_SURFACE_TYPE,
		    EGL_PBUFFER_BIT,
		    EGL_RENDERABLE_TYPE,
		    EGL_OPENGL_ES3_BIT,
		    EGL_RED_SIZE,
		    8,
		    EGL_GREEN_SIZE,
		    8,
		    EGL_BLUE_SIZE,
		    8,
		    EGL_NONE,
		};
		EGLConfig config = nullptr;
		EGLint count = 0;
		if (eglChooseConfig(display, config_attributes, &config, 1, &count) == EGL_TRUE && count == 1) {
			const EGLint pbuffer_attributes[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
			const EGLint context_attributes[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
			surface = eglCreatePbufferSurface(display, config, pbuffer_attributes);
			context = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attributes);
			if (surface != EGL_NO_SURFACE && context != EGL_NO_CONTEXT &&
			    eglMakeCurrent(display, surface, surface, context) == EGL_TRUE) {
				std::lock_guard<std::mutex> lock(g_runtime.mutex);
				ScopedJNIEnv scoped_env(g_runtime.vm);
				started = scoped_env.get() != nullptr &&
				          call_boolean_method(scoped_env.get(), g_runtime.start_vr_method, "nativeStartVR",
				                              reinterpret_cast<jlong>(window), true);
			}
		}
	}

	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		g_runtime.start_succeeded = started;
		g_runtime.start_complete = true;
	}
	if (!started) {
		U_LOG_E("Could not initialize the Qiyu GLES context or start the VR service");
	}
	g_runtime.condition.notify_all();

	if (started) {
		std::unique_lock<std::mutex> lock(g_runtime.mutex);
		g_runtime.condition.wait(lock, [] { return g_runtime.stop_requested; });
		ScopedJNIEnv scoped_env(g_runtime.vm);
		if (scoped_env.get() == nullptr ||
		    !call_boolean_method(scoped_env.get(), g_runtime.end_vr_method, "nativeEndVR")) {
			U_LOG_E("Qiyu SDK failed to end VR");
		}
	}

	if (display != EGL_NO_DISPLAY) {
		eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		if (context != EGL_NO_CONTEXT) {
			eglDestroyContext(display, context);
		}
		if (surface != EGL_NO_SURFACE) {
			eglDestroySurface(display, surface);
		}
		eglTerminate(display);
	}

	ANativeWindow_release(window);
}

void
device_released()
{
	bool release_sdk = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		if (g_runtime.device_count > 0) {
			--g_runtime.device_count;
		}
		release_sdk = g_runtime.device_count == 0 && g_runtime.initialized;
	}
	if (release_sdk) {
		qiyu_driver_stop_vr();
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		ScopedJNIEnv scoped_env(g_runtime.vm);
		if (scoped_env.get() == nullptr ||
		    !call_boolean_method(scoped_env.get(), g_runtime.release_method, "nativeRelease")) {
			U_LOG_E("Qiyu SDK failed to release");
		}
		g_runtime.initialized = false;
	}
}

void
hmd_destroy(xrt_device *xdev)
{
	device_released();
	u_device_free(xdev);
}

xrt_result_t
hmd_get_pose(xrt_device *, xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation *out_relation)
{
	if (name != XRT_INPUT_GENERIC_HEAD_POSE) {
		return XRT_ERROR_INPUT_UNSUPPORTED;
	}

	*out_relation = {};
	qiyu_HeadPoseState pose_state{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		const FrameSnapshot *best = nullptr;
		int64_t best_delta = INT64_MAX;
		for (const FrameSnapshot &snapshot : g_runtime.snapshots) {
			if (snapshot.frame_id < 0) {
				continue;
			}
			const int64_t delta = std::llabs(snapshot.display_time_ns - at_timestamp_ns);
			if (delta < best_delta) {
				best = &snapshot;
				best_delta = delta;
			}
		}
		if (best != nullptr) {
			pose_state = best->head_pose;
		} else if (g_runtime.initialized) {
			ScopedJNIEnv scoped_env(g_runtime.vm);
			JNIEnv *env = scoped_env.get();
			if (env == nullptr) {
				return XRT_ERROR_POSE_NOT_ACTIVE;
			}
			const float prediction_ms = predict_display_time(env);
			if (!std::isfinite(prediction_ms) || prediction_ms < 0.0f ||
			    !predict_head_pose(env, prediction_ms, &pose_state)) {
				return XRT_ERROR_POSE_NOT_ACTIVE;
			}
		} else {
			return XRT_ERROR_POSE_NOT_ACTIVE;
		}
	}

	pose_from_qiyu(pose_state.pose, out_relation->pose);
	out_relation->relation_flags = static_cast<xrt_space_relation_flags>(
	    XRT_SPACE_RELATION_ORIENTATION_VALID_BIT | XRT_SPACE_RELATION_POSITION_VALID_BIT |
	    XRT_SPACE_RELATION_ORIENTATION_TRACKED_BIT | XRT_SPACE_RELATION_POSITION_TRACKED_BIT);
	return XRT_SUCCESS;
}

xrt_result_t
controller_update_inputs(xrt_device *xdev)
{
	auto *controller = reinterpret_cast<QiyuController *>(xdev);
	qiyu_ControllerData left{};
	qiyu_ControllerData right{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		ScopedJNIEnv scoped_env(g_runtime.vm);
		if (g_runtime.initialized &&
		    (scoped_env.get() == nullptr || !get_controller_data(scoped_env.get(), &left, &right))) {
			U_LOG_E("Could not read Qiyu controller data");
		}
	}
	controller->data = controller->left ? left : right;

	const qiyu_ControllerData &data = controller->data;
	for (uint32_t i = 0; i < xdev->input_count; ++i) {
		xrt_input &input = xdev->inputs[i];
		input.active = data.isConnect != 0;
		input.timestamp = os_monotonic_get_ns();
		input.value = {};
		switch (input.name) {
		case XRT_INPUT_TOUCH_X_CLICK:
		case XRT_INPUT_TOUCH_Y_CLICK:
		case XRT_INPUT_TOUCH_A_CLICK:
		case XRT_INPUT_TOUCH_B_CLICK:
		case XRT_INPUT_TOUCH_MENU_CLICK:
		case XRT_INPUT_TOUCH_THUMBSTICK_CLICK:
			input.value.boolean =
			    (data.button &
			     (input.name == XRT_INPUT_TOUCH_MENU_CLICK ? BT_Home_Menu
			      : input.name == XRT_INPUT_TOUCH_THUMBSTICK_CLICK
			          ? BT_JoyStick
			          : (controller->left ? (input.name == XRT_INPUT_TOUCH_X_CLICK ? BT_A_X : BT_B_Y)
			                              : (input.name == XRT_INPUT_TOUCH_A_CLICK ? BT_A_X : BT_B_Y)))) !=
			    0;
			break;
		case XRT_INPUT_TOUCH_TRIGGER_VALUE: input.value.vec1.x = data.triggerForce; break;
		case XRT_INPUT_TOUCH_SQUEEZE_VALUE: input.value.vec1.x = data.gripForce; break;
		case XRT_INPUT_TOUCH_THUMBSTICK: input.value.vec2 = {data.joyStickPos.x, data.joyStickPos.y}; break;
		case XRT_INPUT_TOUCH_X_TOUCH:
		case XRT_INPUT_TOUCH_Y_TOUCH:
		case XRT_INPUT_TOUCH_A_TOUCH:
		case XRT_INPUT_TOUCH_B_TOUCH:
		case XRT_INPUT_TOUCH_TRIGGER_TOUCH:
			input.value.boolean =
			    (data.buttonTouch &
			     (input.name == XRT_INPUT_TOUCH_TRIGGER_TOUCH ? BT_Trigger
			      : controller->left ? (input.name == XRT_INPUT_TOUCH_X_TOUCH ? BT_A_X : BT_B_Y)
			                         : (input.name == XRT_INPUT_TOUCH_A_TOUCH ? BT_A_X : BT_B_Y))) != 0;
			break;
		default: break;
		}
	}
	return XRT_SUCCESS;
}

xrt_result_t
controller_get_pose(xrt_device *xdev, xrt_input_name name, int64_t, xrt_space_relation *out_relation)
{
	auto *controller = reinterpret_cast<QiyuController *>(xdev);
	if (name != XRT_INPUT_TOUCH_GRIP_POSE && name != XRT_INPUT_TOUCH_AIM_POSE) {
		return XRT_ERROR_INPUT_UNSUPPORTED;
	}
	if (!controller->data.isConnect) {
		out_relation->pose = XRT_POSE_IDENTITY;
		out_relation->relation_flags = static_cast<xrt_space_relation_flags>(0);
		return XRT_SUCCESS;
	}

	qiyu_HeadPose pose{};
	pose.position = controller->data.position;
	pose.rotation = controller->data.rotation;
	pose_from_qiyu(pose, out_relation->pose);
	out_relation->linear_velocity = {controller->data.velocity.x, controller->data.velocity.y,
	                                 controller->data.velocity.z};
	out_relation->angular_velocity = {controller->data.angVelocity.x, controller->data.angVelocity.y,
	                                  controller->data.angVelocity.z};
	out_relation->relation_flags = static_cast<xrt_space_relation_flags>(
	    XRT_SPACE_RELATION_ORIENTATION_VALID_BIT | XRT_SPACE_RELATION_POSITION_VALID_BIT |
	    XRT_SPACE_RELATION_ORIENTATION_TRACKED_BIT | XRT_SPACE_RELATION_POSITION_TRACKED_BIT |
	    XRT_SPACE_RELATION_LINEAR_VELOCITY_VALID_BIT | XRT_SPACE_RELATION_ANGULAR_VELOCITY_VALID_BIT);
	return XRT_SUCCESS;
}

void
controller_destroy(xrt_device *xdev)
{
	device_released();
	u_device_free(xdev);
}

} // namespace

extern "C" bool
qiyu_driver_start_vr(ANativeWindow *window)
{
	if (window == nullptr) {
		return false;
	}

	std::unique_lock<std::mutex> lock(g_runtime.mutex);
	if (!g_runtime.initialized) {
		return false;
	}
	if (g_runtime.submit_thread.joinable()) {
		return g_runtime.start_succeeded;
	}
	ANativeWindow_acquire(window);
	g_runtime.stop_requested = false;
	g_runtime.start_complete = false;
	g_runtime.start_succeeded = false;
	try {
		g_runtime.submit_thread = std::thread(qiyu_worker, window);
	} catch (const std::system_error &error) {
		ANativeWindow_release(window);
		U_LOG_E("Could not start Qiyu worker thread: %s", error.what());
		return false;
	}
	g_runtime.condition.wait(lock, [] { return g_runtime.start_complete; });
	return g_runtime.start_succeeded;
}

extern "C" void
qiyu_driver_stop_vr()
{
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		if (!g_runtime.submit_thread.joinable()) {
			return;
		}
		g_runtime.stop_requested = true;
	}
	g_runtime.condition.notify_all();
	g_runtime.submit_thread.join();
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	g_runtime.start_complete = false;
	g_runtime.start_succeeded = false;
}

extern "C" bool
qiyu_driver_capture_frame(int64_t frame_id, int64_t *out_display_time_ns)
{
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	if (!g_runtime.initialized) {
		return false;
	}

	ScopedJNIEnv scoped_env(g_runtime.vm);
	JNIEnv *env = scoped_env.get();
	if (env == nullptr) {
		return false;
	}
	const float prediction_ms = predict_display_time(env);
	if (!std::isfinite(prediction_ms) || prediction_ms < 0.0f) {
		return false;
	}
	const int64_t display_time_ns =
	    static_cast<int64_t>(os_monotonic_get_ns() + static_cast<uint64_t>(prediction_ms * 1000000.0f));
	FrameSnapshot &snapshot = g_runtime.snapshots[g_runtime.snapshot_index++ % kSnapshotCount];
	snapshot.frame_id = frame_id;
	snapshot.display_time_ns = display_time_ns;
	snapshot.prediction_ms = prediction_ms;
	if (!predict_head_pose(env, prediction_ms, &snapshot.head_pose)) {
		snapshot.frame_id = -1;
		return false;
	}
	if (out_display_time_ns != nullptr) {
		*out_display_time_ns = display_time_ns;
	}
	return true;
}

extern "C" xrt_device *
qiyu_hmd_create()
{
	if (!runtime_initialize()) {
		return nullptr;
	}

	const auto flags = static_cast<u_device_alloc_flags>(U_DEVICE_ALLOC_HMD | U_DEVICE_ALLOC_TRACKING_NONE);
	auto *hmd = U_DEVICE_ALLOCATE(QiyuHmd, flags, 1, 0);
	hmd->base.name = XRT_DEVICE_GENERIC_HMD;
	hmd->base.device_type = XRT_DEVICE_TYPE_HMD;
	hmd->base.destroy = hmd_destroy;
	hmd->base.update_inputs = u_device_noop_update_inputs;
	hmd->base.get_tracked_pose = hmd_get_pose;
	hmd->base.get_view_poses = u_device_get_view_poses;
	hmd->base.get_visibility_mask = u_device_get_visibility_mask;
	hmd->base.inputs[0].name = XRT_INPUT_GENERIC_HEAD_POSE;
	hmd->base.supported.orientation_tracking = true;
	hmd->base.supported.position_tracking = true;
	hmd->base.tracking_origin->type = XRT_TRACKING_TYPE_OTHER;
	std::snprintf(hmd->base.str, XRT_DEVICE_NAME_LEN, "Qiyu VR Headset");
	std::snprintf(hmd->base.serial, XRT_DEVICE_NAME_LEN, "Qiyu");

	const qiyu_DeviceInfo &info = g_runtime.device_info;
	const uint32_t width = static_cast<uint32_t>(info.iEyeTargetWidth);
	const uint32_t height = static_cast<uint32_t>(info.iEyeTargetHeight);
	if (width == 0 || height == 0) {
		U_LOG_E("Qiyu returned invalid eye-buffer dimensions");
		hmd_destroy(&hmd->base);
		return nullptr;
	}
	hmd->base.hmd->view_count = 2;
	hmd->base.hmd->screens[0].w_pixels = width * 2;
	hmd->base.hmd->screens[0].h_pixels = height;
	hmd->base.hmd->blend_modes[0] = XRT_BLEND_MODE_OPAQUE;
	hmd->base.hmd->blend_mode_count = 1;
	hmd->base.hmd->distortion.models = XRT_DISTORTION_MODEL_NONE;
	hmd->base.hmd->distortion.preferred = XRT_DISTORTION_MODEL_NONE;
	const qiyu_ViewFrustum *frusta[] = {&info.frustumLeftEye, &info.frustumRightEye};
	for (uint32_t i = 0; i < 2; ++i) {
		auto &view = hmd->base.hmd->views[i];
		view.display.w_pixels = width;
		view.display.h_pixels = height;
		view.viewport.x_pixels = width * i;
		view.viewport.y_pixels = 0;
		view.viewport.w_pixels = width;
		view.viewport.h_pixels = height;
		view.rot = u_device_rotation_ident;
		const qiyu_ViewFrustum &f = *frusta[i];
		if (f.near <= 0.0f) {
			U_LOG_E("Qiyu returned an invalid eye frustum");
			hmd_destroy(&hmd->base);
			return nullptr;
		}
		hmd->base.hmd->distortion.fov[i] = {std::atan2(f.left, f.near), std::atan2(f.right, f.near),
		                                    std::atan2(f.top, f.near), std::atan2(f.bottom, f.near)};
	}
	u_distortion_mesh_set_none(&hmd->base);

	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		++g_runtime.device_count;
	}
	return &hmd->base;
}

extern "C" xrt_device *
qiyu_controller_create(bool left, xrt_tracking_origin *origin)
{
	if (!g_runtime.initialized || origin == nullptr) {
		return nullptr;
	}
	const xrt_input_name left_inputs[] = {
	    XRT_INPUT_TOUCH_X_CLICK,       XRT_INPUT_TOUCH_X_TOUCH,       XRT_INPUT_TOUCH_Y_CLICK,
	    XRT_INPUT_TOUCH_Y_TOUCH,       XRT_INPUT_TOUCH_MENU_CLICK,    XRT_INPUT_TOUCH_SQUEEZE_VALUE,
	    XRT_INPUT_TOUCH_TRIGGER_TOUCH, XRT_INPUT_TOUCH_TRIGGER_VALUE, XRT_INPUT_TOUCH_THUMBSTICK_CLICK,
	    XRT_INPUT_TOUCH_THUMBSTICK,    XRT_INPUT_TOUCH_GRIP_POSE,     XRT_INPUT_TOUCH_AIM_POSE};
	const xrt_input_name right_inputs[] = {
	    XRT_INPUT_TOUCH_A_CLICK,       XRT_INPUT_TOUCH_A_TOUCH,       XRT_INPUT_TOUCH_B_CLICK,
	    XRT_INPUT_TOUCH_B_TOUCH,       XRT_INPUT_TOUCH_MENU_CLICK,    XRT_INPUT_TOUCH_SQUEEZE_VALUE,
	    XRT_INPUT_TOUCH_TRIGGER_TOUCH, XRT_INPUT_TOUCH_TRIGGER_VALUE, XRT_INPUT_TOUCH_THUMBSTICK_CLICK,
	    XRT_INPUT_TOUCH_THUMBSTICK,    XRT_INPUT_TOUCH_GRIP_POSE,     XRT_INPUT_TOUCH_AIM_POSE};
	auto *controller = U_DEVICE_ALLOCATE(QiyuController, U_DEVICE_ALLOC_TRACKING_NONE,
	                                     sizeof(left_inputs) / sizeof(left_inputs[0]), 0);
	controller->base.name = XRT_DEVICE_TOUCH_CONTROLLER;
	controller->base.device_type =
	    left ? XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER : XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER;
	controller->base.destroy = controller_destroy;
	controller->base.update_inputs = controller_update_inputs;
	controller->base.get_tracked_pose = controller_get_pose;
	controller->base.tracking_origin = origin;
	controller->left = left;
	for (uint32_t i = 0; i < controller->base.input_count; ++i) {
		controller->base.inputs[i].name = left ? left_inputs[i] : right_inputs[i];
	}
	std::snprintf(controller->base.str, XRT_DEVICE_NAME_LEN, "Qiyu %s Controller", left ? "Left" : "Right");
	std::snprintf(controller->base.serial, XRT_DEVICE_NAME_LEN, "Qiyu %s", left ? "Left" : "Right");
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		++g_runtime.device_count;
	}
	return &controller->base;
}
