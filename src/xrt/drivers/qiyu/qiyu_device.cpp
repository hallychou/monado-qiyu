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
#include "util/u_handles.h"
#include "util/u_distortion_mesh.h"
#include "util/u_logging.h"
#include "vk/vk_image_allocator.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_tracking.h"
#include "xrt/xrt_compositor.h"

#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <android/hardware_buffer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <poll.h>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unistd.h>

namespace {

constexpr size_t kSnapshotCount = 16;
constexpr size_t kOutputSlotCount = QIYU_OUTPUT_SLOT_COUNT;
constexpr int32_t kInvalidOutputSlot = -1;
constexpr auto kOutputSlotAcquireTimeout = std::chrono::milliseconds(100);

struct FrameSnapshot
{
	int64_t frame_id = -1;
	int64_t display_time_ns = 0;
	float prediction_ms = 0.0f;
	qiyu_HeadPoseState head_pose{};
};

enum class OutputSlotState
{
	Free,
	Reserved,
	Ready,
	Submitting,
	InFlight,
};

enum class OutputWorkerStage
{
	Idle,
	WaitingForFence,
	Submitting,
	EndingVR,
};

struct OutputImage
{
	AHardwareBuffer *buffer = nullptr;
	vk_image_collection vkic{};
	EGLImageKHR egl_image = EGL_NO_IMAGE_KHR;
	GLuint texture = 0;
};

struct DirectImageUse
{
	xrt_swapchain *swapchain = nullptr;
	uint32_t image_index = 0;
};

struct DirectTexture
{
	AHardwareBuffer *buffer = nullptr;
	EGLImageKHR egl_image = EGL_NO_IMAGE_KHR;
	GLuint texture = 0;
	bool srgb = false;
};

struct OutputSlot
{
	OutputImage eyes[QIYU_OUTPUT_EYE_COUNT];
	DirectImageUse direct_use{};
	OutputSlotState state = OutputSlotState::Free;
	uint64_t generation = 0;
	bool ever_used = false;
};

struct OutputPacket
{
	int32_t slot = kInvalidOutputSlot;
	int64_t frame_id = -1;
	int fence_fd = -1;
	VkFence vk_fence = VK_NULL_HANDLE;
	uint64_t fence_wait_ns = 0;
	bool used_cpu_fence = false;
	bool direct = false;
	AHardwareBuffer *direct_buffer = nullptr;
	bool srgb = false;
	bool flip_y = false;
	FrameSnapshot snapshot{};
};

struct Runtime
{
	std::mutex lifecycle_mutex;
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
	jmethodID start_controller_vibration_method = nullptr;
	jmethodID submit_frame_method = nullptr;
	jmethodID submit_direct_frame_method = nullptr;
	jmethodID start_vr_method = nullptr;
	jmethodID end_vr_method = nullptr;
	jmethodID release_method = nullptr;
	std::thread submit_thread;
	std::thread fence_thread;
	std::deque<OutputPacket> output_queue;
	std::deque<OutputPacket> ready_output_queue;
	std::array<OutputSlot, kOutputSlotCount> output_slots{};
	struct vk_bundle *output_vk = nullptr;
	PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC get_native_client_buffer = nullptr;
	PFNEGLCREATEIMAGEKHRPROC create_image = nullptr;
	PFNEGLDESTROYIMAGEKHRPROC destroy_image = nullptr;
	PFNEGLCREATESYNCKHRPROC create_sync = nullptr;
	PFNEGLWAITSYNCKHRPROC wait_sync = nullptr;
	PFNEGLDESTROYSYNCKHRPROC destroy_sync = nullptr;
	PFNGLEGLIMAGETARGETTEXTURE2DOESPROC image_target_texture = nullptr;
	PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC image_target_texture_storage = nullptr;
	std::unordered_map<AHardwareBuffer *, DirectTexture> direct_textures;
	size_t snapshot_index = 0;
	int32_t previous_in_flight_slot = kInvalidOutputSlot;
	uint64_t output_generation = 0;
	uint32_t device_count = 0;
	bool initialized = false;
	bool stop_requested = false;
	bool start_complete = false;
	bool start_succeeded = false;
	bool submit_worker_exited = true;
	bool fence_worker_exited = true;
	bool surface_paused = false;
	bool output_init_requested = false;
	bool output_init_complete = false;
	bool output_init_succeeded = false;
	bool output_initialized = false;
	bool egl_srgb_image_available = false;
	bool native_fence_sync_available = false;
	bool first_frame_submitted = false;
	bool output_state_logged = false;
	bool first_output_packet_queued = false;
	bool first_output_packet_received = false;
	bool first_output_fence_wait_logged = false;
	bool first_output_fence_wait_completed = false;
	bool first_qiyu_submit_started = false;
	bool first_qiyu_submit_returned = false;
	bool gl_semaphore_available = false;
	bool gl_semaphore_fd_available = false;
	uint64_t last_output_slot_timeout_log_ns = 0;
	uint64_t last_stale_output_log_ns = 0;
	OutputWorkerStage output_worker_stage = OutputWorkerStage::Idle;
	OutputWorkerStage fence_worker_stage = OutputWorkerStage::Idle;
	int64_t output_worker_frame_id = -1;
	int64_t fence_worker_frame_id = -1;
	uint32_t output_width = 0;
	uint32_t output_height = 0;
	std::atomic<float> tracking_height_correction{0.0f};
};

Runtime g_runtime;

void
release_direct_image_use(DirectImageUse &use)
{
	if (use.swapchain == nullptr) {
		return;
	}
	xrt_swapchain_dec_image_use(use.swapchain, use.image_index);
	xrt_swapchain_reference(&use.swapchain, nullptr);
	use.image_index = 0;
}

void
driver_cancel_output_slot(int32_t slot_index);
void
driver_stop_vr_locked(bool clear_surface_pause);
bool
driver_start_vr_locked(ANativeWindow *window);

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

	JNIEnv *
	get() const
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

void
head_pose_from_qiyu(const qiyu_HeadPose &source, xrt_pose &out)
{
	pose_from_qiyu(source, out);
	out.orientation.x = -out.orientation.x;
	out.orientation.y = -out.orientation.y;
	out.orientation.z = -out.orientation.z;
	out.position.x = -out.position.x;
	out.position.y = -out.position.y;
	out.position.z = -out.position.z;
}

bool
load_qiyu_sdk_jni(JavaVM *vm, jobject activity)
{
	bool initialized = false;
	if (!android_call_runtime_activity_boolean_method(vm, activity,
	                                                  "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap",
	                                                  "initializeQiyuSdk", activity, &initialized)) {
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
	g_runtime.java_class = android_get_activity_class(g_runtime.vm, android_globals_get_activity(),
	                                                  "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap");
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
	    {"startControllerVibrationOnUiThread", "(IFF)Z", &g_runtime.start_controller_vibration_method},
	    {"nativeSubmitFrame", "(II[F[JF)Z", &g_runtime.submit_frame_method},
	    {"nativeSubmitDirectFrame", "(I[F[JFZ)Z", &g_runtime.submit_direct_frame_method},
	    {"nativeStartVR", "(J[F)Z", &g_runtime.start_vr_method},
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

bool
predict_display_time(JNIEnv *env, float *out_display_time_ms)
{
	if (env == nullptr || out_display_time_ms == nullptr) {
		return false;
	}

	*out_display_time_ms = env->CallStaticFloatMethod(g_runtime.java_class, g_runtime.predict_display_time_method);
	return check_jni_result(env, "nativePredictDisplayTime");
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
	const jboolean result = env->CallStaticBooleanMethod(g_runtime.java_class, g_runtime.predict_head_pose_method,
	                                                     static_cast<jfloat>(prediction_ms), pose, metadata);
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
				controller.velocity = {floats[offset + 11], floats[offset + 12], -floats[offset + 13]};
				controller.angVelocity = {floats[offset + 14], floats[offset + 15],
				                          -floats[offset + 16]};
			}
		}
	}
	env->DeleteLocalRef(values);
	env->DeleteLocalRef(states);
	return success;
}

bool
start_controller_vibration(qiyu_ControllerMask controller_mask, float amplitude, float duration)
{
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	ScopedJNIEnv scoped_env(g_runtime.vm);
	JNIEnv *env = scoped_env.get();
	if (env == nullptr || g_runtime.java_class == nullptr ||
	    g_runtime.start_controller_vibration_method == nullptr) {
		return false;
	}
	const jboolean result = env->CallStaticBooleanMethod(g_runtime.java_class,
	                                                    g_runtime.start_controller_vibration_method,
	                                                    static_cast<jint>(controller_mask), amplitude, duration);
	return result == JNI_TRUE && check_jni_result(env, "startControllerVibrationOnUiThread");
}

bool
call_boolean_method(JNIEnv *env, jmethodID method, const char *name, jlong argument = 0, bool with_argument = false)
{
	const jboolean result = with_argument ? env->CallStaticBooleanMethod(g_runtime.java_class, method, argument)
	                                      : env->CallStaticBooleanMethod(g_runtime.java_class, method);
	const bool no_exception = check_jni_result(env, name);
	return result == JNI_TRUE && no_exception;
}

bool
call_start_vr_method(JNIEnv *env, jlong window, float *out_tracking_offset)
{
	jfloatArray tracking_offset = env->NewFloatArray(1);
	if (tracking_offset == nullptr || !check_jni_result(env, "allocate Qiyu tracking offset")) {
		if (tracking_offset != nullptr) {
			env->DeleteLocalRef(tracking_offset);
		}
		return false;
	}

	const jboolean result =
	    env->CallStaticBooleanMethod(g_runtime.java_class, g_runtime.start_vr_method, window, tracking_offset);
	const bool no_exception = check_jni_result(env, "nativeStartVR");
	bool success = result == JNI_TRUE && no_exception;
	if (success) {
		jfloat value = 0.0f;
		env->GetFloatArrayRegion(tracking_offset, 0, 1, &value);
		success = check_jni_result(env, "read Qiyu tracking offset") && std::isfinite(value);
		if (success) {
			*out_tracking_offset = value;
		} else {
			U_LOG_E("Qiyu returned an invalid tracking height correction");
		}
	}
	env->DeleteLocalRef(tracking_offset);
	return success;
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

bool
has_egl_extension(const char *extensions, const char *name)
{
	if (extensions == nullptr || name == nullptr) {
		return false;
	}
	const size_t name_length = strlen(name);
	const char *extension = extensions;
	while ((extension = strstr(extension, name)) != nullptr) {
		const bool starts_at_boundary = extension == extensions || extension[-1] == ' ';
		const char after = extension[name_length];
		if (starts_at_boundary && (after == '\0' || after == ' ')) {
			return true;
		}
		extension += name_length;
	}
	return false;
}

void
destroy_output_gl(EGLDisplay display)
{
	for (auto &entry : g_runtime.direct_textures) {
		DirectTexture &image = entry.second;
		if (image.texture != 0) {
			glDeleteTextures(1, &image.texture);
		}
		if (image.egl_image != EGL_NO_IMAGE_KHR && g_runtime.destroy_image != nullptr) {
			g_runtime.destroy_image(display, image.egl_image);
		}
		if (image.buffer != nullptr) {
			AHardwareBuffer_release(image.buffer);
		}
	}
	g_runtime.direct_textures.clear();

	for (OutputSlot &slot : g_runtime.output_slots) {
		for (OutputImage &image : slot.eyes) {
			if (image.texture != 0) {
				glDeleteTextures(1, &image.texture);
				image.texture = 0;
			}
			if (image.egl_image != EGL_NO_IMAGE_KHR && g_runtime.destroy_image != nullptr) {
				g_runtime.destroy_image(display, image.egl_image);
				image.egl_image = EGL_NO_IMAGE_KHR;
			}
		}
	}
}

bool
create_output_gl(EGLDisplay display, EGLint egl_major, EGLint egl_minor, bool *out_native_fence_sync)
{
	*out_native_fence_sync = false;
	const char *extensions = eglQueryString(display, EGL_EXTENSIONS);
	const bool has_native_buffer = has_egl_extension(extensions, "EGL_ANDROID_image_native_buffer");
	g_runtime.egl_srgb_image_available =
	    has_egl_extension(extensions, "EGL_KHR_gl_colorspace") || egl_major > 1 || (egl_major == 1 && egl_minor >= 5);
	const bool has_native_fence = has_egl_extension(extensions, "EGL_ANDROID_native_fence_sync");
	const bool has_khr_wait_sync = has_egl_extension(extensions, "EGL_KHR_wait_sync");
	const bool has_core_wait_sync = egl_major > 1 || (egl_major == 1 && egl_minor >= 5);
	const char *gl_extensions = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
	g_runtime.gl_semaphore_available = has_egl_extension(gl_extensions, "GL_EXT_semaphore");
	g_runtime.gl_semaphore_fd_available = has_egl_extension(gl_extensions, "GL_EXT_semaphore_fd");
	U_LOG_W("Qiyu GLES sync extensions: GL_EXT_semaphore=%d GL_EXT_semaphore_fd=%d",
	        g_runtime.gl_semaphore_available, g_runtime.gl_semaphore_fd_available);
	if (!has_native_buffer) {
		U_LOG_E("Qiyu output requires EGL_ANDROID_image_native_buffer");
		return false;
	}

	g_runtime.get_native_client_buffer = reinterpret_cast<PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC>(
	    eglGetProcAddress("eglGetNativeClientBufferANDROID"));
	g_runtime.create_image = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
	g_runtime.destroy_image = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
	g_runtime.image_target_texture =
	    reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(eglGetProcAddress("glEGLImageTargetTexture2DOES"));
	g_runtime.image_target_texture_storage = nullptr;
	if (has_egl_extension(gl_extensions, "GL_EXT_EGL_image_storage")) {
		g_runtime.image_target_texture_storage = reinterpret_cast<PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC>(
		    eglGetProcAddress("glEGLImageTargetTexStorageEXT"));
	}
	if (g_runtime.get_native_client_buffer == nullptr || g_runtime.create_image == nullptr ||
	    g_runtime.destroy_image == nullptr || g_runtime.image_target_texture == nullptr) {
		U_LOG_E("Could not load the EGL image entry points");
		return false;
	}

	g_runtime.create_sync = nullptr;
	g_runtime.wait_sync = nullptr;
	g_runtime.destroy_sync = nullptr;
	if (has_native_fence && (has_khr_wait_sync || has_core_wait_sync)) {
		g_runtime.create_sync =
		    reinterpret_cast<PFNEGLCREATESYNCKHRPROC>(eglGetProcAddress("eglCreateSyncKHR"));
		g_runtime.wait_sync = reinterpret_cast<PFNEGLWAITSYNCKHRPROC>(
		    eglGetProcAddress(has_khr_wait_sync ? "eglWaitSyncKHR" : "eglWaitSync"));
		if (g_runtime.wait_sync == nullptr && has_core_wait_sync) {
			g_runtime.wait_sync = reinterpret_cast<PFNEGLWAITSYNCKHRPROC>(eglGetProcAddress("eglWaitSync"));
		}
		g_runtime.destroy_sync =
		    reinterpret_cast<PFNEGLDESTROYSYNCKHRPROC>(eglGetProcAddress("eglDestroySyncKHR"));
	}
	if (g_runtime.create_sync != nullptr && g_runtime.wait_sync != nullptr && g_runtime.destroy_sync != nullptr) {
		*out_native_fence_sync = true;
	} else {
		U_LOG_W("EGL native-fence sync unavailable; Qiyu output will wait on the CPU for Vulkan completion");
	}

	const EGLint image_attributes[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
	for (size_t slot_index = 0; slot_index < g_runtime.output_slots.size(); ++slot_index) {
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		for (size_t eye_index = 0; eye_index < sizeof(slot.eyes) / sizeof(slot.eyes[0]); ++eye_index) {
			OutputImage &image = slot.eyes[eye_index];
			U_LOG_W("Binding Qiyu output AHardwareBuffer at slot %zu eye %zu", slot_index, eye_index);
			EGLClientBuffer client_buffer = g_runtime.get_native_client_buffer(image.buffer);
			if (client_buffer == nullptr) {
				U_LOG_E("eglGetNativeClientBufferANDROID failed for a Qiyu output buffer");
				destroy_output_gl(display);
				return false;
			}
			image.egl_image = g_runtime.create_image(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
			                                         client_buffer, image_attributes);
			if (image.egl_image == EGL_NO_IMAGE_KHR) {
				U_LOG_E("eglCreateImageKHR failed for a Qiyu output buffer: 0x%x", eglGetError());
				destroy_output_gl(display);
				return false;
			}
			glGenTextures(1, &image.texture);
			glBindTexture(GL_TEXTURE_2D, image.texture);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			g_runtime.image_target_texture(GL_TEXTURE_2D, image.egl_image);
			if (glGetError() != GL_NO_ERROR) {
				U_LOG_E("Could not bind an AHardwareBuffer EGLImage to a GLES texture");
				destroy_output_gl(display);
				return false;
			}
			U_LOG_W("Bound Qiyu output AHardwareBuffer at slot %zu eye %zu", slot_index, eye_index);
		}
	}
	return true;
}

bool
get_direct_texture(EGLDisplay display, AHardwareBuffer *buffer, bool srgb, GLuint *out_texture)
{
	if (buffer == nullptr || out_texture == nullptr || g_runtime.image_target_texture_storage == nullptr) {
		return false;
	}
	auto existing = g_runtime.direct_textures.find(buffer);
	if (existing != g_runtime.direct_textures.end()) {
		if (existing->second.srgb != srgb) {
			U_LOG_E("A cached Qiyu direct texture was requested with a different color space");
			return false;
		}
		*out_texture = existing->second.texture;
		return true;
	}
	if (srgb && !g_runtime.egl_srgb_image_available) {
		return false;
	}

	static bool logged_direct_texture_colorspace = false;
	if (!logged_direct_texture_colorspace) {
		U_LOG_W("DIRECT_PATH_EGL_COLORSPACE: srgb=%d attribute=%s",
		        srgb,
		        srgb ? "EGL_GL_COLORSPACE_SRGB_KHR" : "default linear");
		logged_direct_texture_colorspace = true;
	}

	AHardwareBuffer_Desc desc{};
	AHardwareBuffer_describe(buffer, &desc);
	if (desc.layers != 2 || desc.format != AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM ||
	    (desc.usage & AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE) == 0 ||
	    (desc.usage & AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT) != 0) {
		return false;
	}

	EGLClientBuffer client_buffer = g_runtime.get_native_client_buffer(buffer);
	if (client_buffer == nullptr) {
		U_LOG_E("eglGetNativeClientBufferANDROID failed for a direct Qiyu swapchain image");
		return false;
	}
	const EGLint linear_image_attributes[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
	const EGLint srgb_image_attributes[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_GL_COLORSPACE_KHR,
	                                        EGL_GL_COLORSPACE_SRGB_KHR, EGL_NONE};
	DirectTexture image{};
	image.egl_image = g_runtime.create_image(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, client_buffer,
	                                         srgb ? srgb_image_attributes : linear_image_attributes);
	if (image.egl_image == EGL_NO_IMAGE_KHR) {
		U_LOG_E("eglCreateImageKHR failed for a direct Qiyu swapchain image: 0x%x", eglGetError());
		return false;
	}

	glGenTextures(1, &image.texture);
	glBindTexture(GL_TEXTURE_2D_ARRAY, image.texture);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	g_runtime.image_target_texture_storage(GL_TEXTURE_2D_ARRAY, image.egl_image, nullptr);
	glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
	if (glGetError() != GL_NO_ERROR) {
		U_LOG_E("Could not bind a direct swapchain AHardwareBuffer to a GLES texture array");
		glDeleteTextures(1, &image.texture);
		g_runtime.destroy_image(display, image.egl_image);
		return false;
	}

	AHardwareBuffer_acquire(buffer);
	image.buffer = buffer;
	image.srgb = srgb;
	*out_texture = image.texture;
	g_runtime.direct_textures.emplace(buffer, image);
	return true;
}

bool
wait_for_vulkan(EGLDisplay display, int *fence_fd)
{
	if (*fence_fd < 0 || g_runtime.create_sync == nullptr || g_runtime.wait_sync == nullptr ||
	    g_runtime.destroy_sync == nullptr) {
		return false;
	}

	const EGLint attributes[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, *fence_fd, EGL_NONE};
	EGLSyncKHR sync = g_runtime.create_sync(display, EGL_SYNC_NATIVE_FENCE_ANDROID, attributes);
	if (sync == EGL_NO_SYNC_KHR) {
		close(*fence_fd);
		*fence_fd = -1;
		U_LOG_E("eglCreateSyncKHR failed to import the Vulkan fence: 0x%x", eglGetError());
		return false;
	}
	*fence_fd = -1;
	const EGLBoolean waited = g_runtime.wait_sync(display, sync, 0);
	g_runtime.destroy_sync(display, sync);
	if (waited != EGL_TRUE) {
		U_LOG_E("eglWaitSyncKHR failed for the Vulkan output fence: 0x%x", eglGetError());
		return false;
	}
	return true;
}

bool
wait_for_native_fence_fd(int fence_fd, int timeout_ms)
{
	if (fence_fd < 0) {
		return true;
	}

	pollfd descriptor{};
	descriptor.fd = fence_fd;
	descriptor.events = POLLIN;
	int result;
	do {
		result = poll(&descriptor, 1, timeout_ms);
	} while (result < 0 && errno == EINTR);

	return result > 0 && (descriptor.revents & (POLLIN | POLLERR | POLLHUP)) != 0;
}

bool
native_fence_is_signaled(int fence_fd)
{
	return wait_for_native_fence_fd(fence_fd, 0);
}

bool
wait_for_vulkan_fence(struct vk_bundle *vk, VkFence fence)
{
	if (vk == nullptr || fence == VK_NULL_HANDLE) {
		return false;
	}

	const VkResult result = vk->vkWaitForFences(vk->device, 1, &fence, VK_TRUE, UINT64_MAX);
	vk->vkDestroyFence(vk->device, fence, nullptr);
	if (result != VK_SUCCESS) {
		U_LOG_E("Could not wait for Qiyu output fence on the submit thread: %d", result);
		return false;
	}
	return true;
}

bool
call_submit_frame(JNIEnv *env, const OutputPacket &packet, const FrameSnapshot &snapshot, float delta_time)
{
	jfloatArray pose = env->NewFloatArray(7);
	jlongArray metadata = env->NewLongArray(4);
	if (pose == nullptr || metadata == nullptr || !check_jni_result(env, "allocate submitted frame pose")) {
		if (pose != nullptr) {
			env->DeleteLocalRef(pose);
		}
		if (metadata != nullptr) {
			env->DeleteLocalRef(metadata);
		}
		return false;
	}

	const jfloat pose_values[] = {snapshot.head_pose.pose.position.x, snapshot.head_pose.pose.position.y,
	                              snapshot.head_pose.pose.position.z, snapshot.head_pose.pose.rotation.x,
	                              snapshot.head_pose.pose.rotation.y, snapshot.head_pose.pose.rotation.z,
	                              snapshot.head_pose.pose.rotation.w};
	const jlong metadata_values[] = {snapshot.head_pose.poseStatus,
	                                 static_cast<jlong>(snapshot.head_pose.poseTimeStampNs),
	                                 static_cast<jlong>(snapshot.head_pose.poseFetchTimeNs),
	                                 static_cast<jlong>(snapshot.head_pose.expectedDisplayTimeNs)};
	env->SetFloatArrayRegion(pose, 0, 7, pose_values);
	env->SetLongArrayRegion(metadata, 0, 4, metadata_values);
	bool success = check_jni_result(env, "write submitted frame pose");
	if (success) {
		const OutputSlot &slot = g_runtime.output_slots[packet.slot];
		const jboolean result = env->CallStaticBooleanMethod(
		    g_runtime.java_class, g_runtime.submit_frame_method, static_cast<jint>(slot.eyes[0].texture),
		    static_cast<jint>(slot.eyes[1].texture), pose, metadata, static_cast<jfloat>(delta_time));
		success = result == JNI_TRUE && check_jni_result(env, "nativeSubmitFrame");
	}
	env->DeleteLocalRef(pose);
	env->DeleteLocalRef(metadata);
	return success;
}

bool
call_submit_direct_frame(
    JNIEnv *env, EGLDisplay display, const OutputPacket &packet, const FrameSnapshot &snapshot, float delta_time)
{
	GLuint texture = 0;
	if (env == nullptr || !get_direct_texture(display, packet.direct_buffer, packet.srgb, &texture)) {
		return false;
	}

	jfloatArray pose = env->NewFloatArray(7);
	jlongArray metadata = env->NewLongArray(4);
	if (pose == nullptr || metadata == nullptr || !check_jni_result(env, "allocate direct frame pose")) {
		if (pose != nullptr) {
			env->DeleteLocalRef(pose);
		}
		if (metadata != nullptr) {
			env->DeleteLocalRef(metadata);
		}
		return false;
	}

	const jfloat pose_values[] = {snapshot.head_pose.pose.position.x, snapshot.head_pose.pose.position.y,
	                              snapshot.head_pose.pose.position.z, snapshot.head_pose.pose.rotation.x,
	                              snapshot.head_pose.pose.rotation.y, snapshot.head_pose.pose.rotation.z,
	                              snapshot.head_pose.pose.rotation.w};
	const jlong metadata_values[] = {snapshot.head_pose.poseStatus,
	                                 static_cast<jlong>(snapshot.head_pose.poseTimeStampNs),
	                                 static_cast<jlong>(snapshot.head_pose.poseFetchTimeNs),
	                                 static_cast<jlong>(snapshot.head_pose.expectedDisplayTimeNs)};
	env->SetFloatArrayRegion(pose, 0, 7, pose_values);
	env->SetLongArrayRegion(metadata, 0, 4, metadata_values);
	bool success = check_jni_result(env, "write direct frame pose");
	if (success) {
		const jboolean result = env->CallStaticBooleanMethod(
		    g_runtime.java_class, g_runtime.submit_direct_frame_method, static_cast<jint>(texture), pose,
		    metadata, static_cast<jfloat>(delta_time), packet.flip_y ? JNI_TRUE : JNI_FALSE);
		success = result == JNI_TRUE && check_jni_result(env, "nativeSubmitDirectFrame");
	}
	env->DeleteLocalRef(pose);
	env->DeleteLocalRef(metadata);
	return success;
}

void
qiyu_fence_worker()
{
	uint64_t timing_window_start_ns = 0;
	uint64_t fence_wait_total_ns = 0;
	uint64_t fence_wait_max_ns = 0;
	uint32_t timing_frame_count = 0;
	uint32_t cpu_fence_frame_count = 0;

	for (;;) {
		OutputPacket packet{};
		{
			std::unique_lock<std::mutex> lock(g_runtime.mutex);
			g_runtime.condition.wait(lock, [] { return g_runtime.stop_requested || !g_runtime.output_queue.empty(); });
			if (g_runtime.stop_requested && g_runtime.output_queue.empty()) {
				break;
			}
			packet = g_runtime.output_queue.front();
			g_runtime.output_queue.pop_front();
			g_runtime.fence_worker_stage = OutputWorkerStage::WaitingForFence;
			g_runtime.fence_worker_frame_id = packet.frame_id;
		}

		const uint64_t fence_wait_start_ns = os_monotonic_get_ns();
		bool fence_ready = true;
		if (packet.vk_fence != VK_NULL_HANDLE) {
			{
				std::lock_guard<std::mutex> lock(g_runtime.mutex);
				if (!g_runtime.first_output_fence_wait_logged) {
					g_runtime.first_output_fence_wait_logged = true;
					U_LOG_W("Qiyu fence worker is waiting for its first Vulkan output fence");
				}
			}
			packet.used_cpu_fence = true;
			fence_ready = wait_for_vulkan_fence(g_runtime.output_vk, packet.vk_fence);
			packet.vk_fence = VK_NULL_HANDLE;
			bool log_fence_completion = false;
			{
				std::lock_guard<std::mutex> lock(g_runtime.mutex);
				if (!g_runtime.first_output_fence_wait_completed) {
					g_runtime.first_output_fence_wait_completed = true;
					log_fence_completion = true;
				}
			}
			if (log_fence_completion) {
				U_LOG_W("First Qiyu Vulkan fence wait completed: frame=%lld ready=%d",
				        static_cast<long long>(packet.frame_id), fence_ready);
			}
		}
		packet.fence_wait_ns = os_monotonic_get_ns() - fence_wait_start_ns;

		bool queued_ready_packet = false;
		DirectImageUse released_direct_use{};
		{
			std::lock_guard<std::mutex> lock(g_runtime.mutex);
			OutputSlot &slot = g_runtime.output_slots[packet.slot];
			if (fence_ready && !g_runtime.stop_requested) {
				slot.state = OutputSlotState::Ready;
				g_runtime.ready_output_queue.push_back(packet);
				queued_ready_packet = true;
			} else {
				slot.state = OutputSlotState::Free;
				released_direct_use = slot.direct_use;
				slot.direct_use = {};
			}
			g_runtime.fence_worker_stage = OutputWorkerStage::Idle;
			g_runtime.fence_worker_frame_id = -1;
		}
		release_direct_image_use(released_direct_use);
		if (!queued_ready_packet && packet.fence_fd >= 0) {
			close(packet.fence_fd);
		}
		if (!fence_ready) {
			U_LOG_E("Could not wait for Qiyu output frame %lld before submission",
			        static_cast<long long>(packet.frame_id));
		}

		if (fence_ready) {
			if (timing_window_start_ns == 0) {
				timing_window_start_ns = fence_wait_start_ns;
			}
			fence_wait_total_ns += packet.fence_wait_ns;
			fence_wait_max_ns = std::max(fence_wait_max_ns, packet.fence_wait_ns);
			++timing_frame_count;
			cpu_fence_frame_count += packet.used_cpu_fence ? 1 : 0;
			const uint64_t now_ns = os_monotonic_get_ns();
			if (now_ns - timing_window_start_ns >= 1000000000) {
				const double frame_count = static_cast<double>(timing_frame_count);
				U_LOG_W("Qiyu fence worker timing: frames=%u cpu_fence=%u wait_avg/max_ms=%.2f/%.2f",
				        timing_frame_count, cpu_fence_frame_count,
				        static_cast<double>(fence_wait_total_ns) / frame_count / 1000000.0,
				        static_cast<double>(fence_wait_max_ns) / 1000000.0);
				timing_window_start_ns = now_ns;
				fence_wait_total_ns = 0;
				fence_wait_max_ns = 0;
				timing_frame_count = 0;
				cpu_fence_frame_count = 0;
			}
		}
		g_runtime.condition.notify_all();
	}
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		g_runtime.fence_worker_exited = true;
		g_runtime.fence_worker_stage = OutputWorkerStage::Idle;
		g_runtime.fence_worker_frame_id = -1;
	}
	g_runtime.condition.notify_all();
}

void
qiyu_worker(ANativeWindow *window)
{
	EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
	EGLSurface surface = EGL_NO_SURFACE;
	EGLContext context = EGL_NO_CONTEXT;
	EGLint egl_major = 0;
	EGLint egl_minor = 0;
	bool started = false;

	if (display != EGL_NO_DISPLAY && eglInitialize(display, &egl_major, &egl_minor) == EGL_TRUE) {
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
				float tracking_offset = 0.0f;
				started = scoped_env.get() != nullptr &&
				          call_start_vr_method(scoped_env.get(), reinterpret_cast<jlong>(window), &tracking_offset);
				if (started) {
					g_runtime.tracking_height_correction.store(tracking_offset, std::memory_order_release);
					U_LOG_I("Using Qiyu tracking height correction %.4f m in XR coordinates", tracking_offset);
				}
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
		int32_t previous_slot = kInvalidOutputSlot;
		int32_t older_slot = kInvalidOutputSlot;
		uint64_t last_update_ns = 0;
		uint64_t last_submit_failure_log_ns = 0;
		uint64_t timing_window_start_ns = 0;
		uint64_t qiyu_call_total_ns = 0;
		uint64_t qiyu_call_max_ns = 0;
		uint32_t timing_frame_count = 0;
		uint32_t stale_frames_dropped_since_log = 0;
		for (;;) {
			OutputPacket packet;
			FrameSnapshot snapshot;
			bool initialize_output = false;
			uint32_t stale_frames_dropped = 0;
			bool released_stale_slot = false;
			std::array<DirectImageUse, kOutputSlotCount> stale_direct_uses{};
			size_t stale_direct_use_count = 0;
			{
				std::unique_lock<std::mutex> lock(g_runtime.mutex);
				g_runtime.condition.wait(lock, [] {
					return g_runtime.stop_requested || g_runtime.output_init_requested ||
					       !g_runtime.ready_output_queue.empty();
				});
				if (g_runtime.stop_requested) {
					break;
				}
				if (g_runtime.output_init_requested) {
					g_runtime.output_init_requested = false;
					initialize_output = true;
				} else {
					while (g_runtime.ready_output_queue.size() > 1) {
						const OutputPacket &stale_packet = g_runtime.ready_output_queue.front();
						if (!stale_packet.used_cpu_fence &&
						    !native_fence_is_signaled(stale_packet.fence_fd)) {
							break;
						}
						OutputPacket discarded = stale_packet;
						g_runtime.ready_output_queue.pop_front();
						if (discarded.fence_fd >= 0) {
							close(discarded.fence_fd);
						}
						OutputSlot &stale_slot = g_runtime.output_slots[discarded.slot];
						stale_slot.state = OutputSlotState::Free;
						if (stale_slot.direct_use.swapchain != nullptr) {
							stale_direct_uses[stale_direct_use_count++] =
							    stale_slot.direct_use;
							stale_slot.direct_use = {};
						}
						++stale_frames_dropped;
						released_stale_slot = true;
					}
					packet = g_runtime.ready_output_queue.front();
					g_runtime.ready_output_queue.pop_front();
					g_runtime.output_slots[packet.slot].state = OutputSlotState::Submitting;
					g_runtime.output_worker_stage = OutputWorkerStage::Submitting;
					g_runtime.output_worker_frame_id = packet.frame_id;
					snapshot = packet.snapshot;
					if (!g_runtime.first_output_packet_received) {
						g_runtime.first_output_packet_received = true;
						U_LOG_W(
						    "Qiyu submit thread received its first output packet (frame id "
						    "%lld)",
						    static_cast<long long>(packet.frame_id));
					}
				}
			}
			for (size_t i = 0; i < stale_direct_use_count; ++i) {
				release_direct_image_use(stale_direct_uses[i]);
			}
			if (released_stale_slot) {
				g_runtime.condition.notify_all();
			}
			if (stale_frames_dropped > 0) {
				stale_frames_dropped_since_log += stale_frames_dropped;
				const uint64_t now_ns = os_monotonic_get_ns();
				if (now_ns - g_runtime.last_stale_output_log_ns >= 1000000000) {
					g_runtime.last_stale_output_log_ns = now_ns;
					U_LOG_W("Qiyu submit worker dropped stale ready frames=%u",
					        stale_frames_dropped_since_log);
					stale_frames_dropped_since_log = 0;
				}
			}

			if (initialize_output) {
				bool native_fence_sync_available = false;
				const bool output_created =
				    create_output_gl(display, egl_major, egl_minor, &native_fence_sync_available);
				U_LOG_W("Qiyu GLES output initialization returned %d", output_created);
				{
					std::lock_guard<std::mutex> lock(g_runtime.mutex);
					g_runtime.output_init_succeeded = output_created;
					g_runtime.output_init_complete = true;
					g_runtime.output_initialized = output_created;
					g_runtime.native_fence_sync_available = output_created && native_fence_sync_available;
				}
				g_runtime.condition.notify_all();
				continue;
			}

			const bool fence_ready =
			    packet.fence_fd < 0 || wait_for_vulkan(display, &packet.fence_fd);
			{
				std::lock_guard<std::mutex> lock(g_runtime.mutex);
				g_runtime.output_worker_stage =
				    fence_ready && snapshot.frame_id == packet.frame_id ? OutputWorkerStage::Submitting
				                                                        : OutputWorkerStage::Idle;
				if (g_runtime.output_worker_stage == OutputWorkerStage::Idle) {
					g_runtime.output_worker_frame_id = -1;
				}
			}
			bool submitted = false;
			if (snapshot.frame_id == packet.frame_id && fence_ready) {
				const uint64_t now_ns = os_monotonic_get_ns();
				const float delta_time =
				    last_update_ns == 0 ? 0.0f
				                        : static_cast<float>(now_ns - last_update_ns) / 1000000000.0f;
				last_update_ns = now_ns;
				bool log_submit_start = false;
				{
					std::lock_guard<std::mutex> lock(g_runtime.mutex);
					if (!g_runtime.first_qiyu_submit_started) {
						g_runtime.first_qiyu_submit_started = true;
						log_submit_start = true;
					}
				}
				if (log_submit_start) {
					U_LOG_W("Calling qiyu_SubmitFrame for the first %s frame %lld",
					        packet.direct ? "direct" : "composed",
					        static_cast<long long>(packet.frame_id));
				}
				const uint64_t qiyu_call_start_ns = os_monotonic_get_ns();
				ScopedJNIEnv scoped_env(g_runtime.vm);
				if (scoped_env.get() != nullptr) {
					submitted =
					    packet.direct
					        ? call_submit_direct_frame(scoped_env.get(), display, packet, snapshot,
					                                   delta_time)
					        : call_submit_frame(scoped_env.get(), packet, snapshot, delta_time);
				}
				const uint64_t qiyu_call_end_ns = os_monotonic_get_ns();
				bool log_submit_return = false;
				{
					std::lock_guard<std::mutex> lock(g_runtime.mutex);
					if (!g_runtime.first_qiyu_submit_returned) {
						g_runtime.first_qiyu_submit_returned = true;
						log_submit_return = true;
					}
					g_runtime.output_worker_stage = OutputWorkerStage::Idle;
					g_runtime.output_worker_frame_id = -1;
				}
				if (log_submit_return) {
					U_LOG_W("qiyu_SubmitFrame returned for the first composed frame: accepted=%d",
					        submitted);
				}
				if (timing_window_start_ns == 0) {
					timing_window_start_ns = qiyu_call_start_ns;
				}
				const uint64_t qiyu_call_ns = qiyu_call_end_ns - qiyu_call_start_ns;
				qiyu_call_total_ns += qiyu_call_ns;
				qiyu_call_max_ns = std::max(qiyu_call_max_ns, qiyu_call_ns);
				++timing_frame_count;
				if (qiyu_call_end_ns - timing_window_start_ns >= 1000000000) {
					const double frame_count = static_cast<double>(timing_frame_count);
					U_LOG_W("Qiyu submit worker timing: frames=%u qiyu_call_avg/max_ms=%.2f/%.2f",
					        timing_frame_count,
					        static_cast<double>(qiyu_call_total_ns) / frame_count / 1000000.0,
					        static_cast<double>(qiyu_call_max_ns) / 1000000.0);
					timing_window_start_ns = qiyu_call_end_ns;
					qiyu_call_total_ns = 0;
					qiyu_call_max_ns = 0;
					timing_frame_count = 0;
				}
				if (!submitted && now_ns - last_submit_failure_log_ns >= 1000000000) {
					U_LOG_E("Qiyu did not accept %s frame %lld",
					        packet.direct ? "direct" : "composed",
					        static_cast<long long>(packet.frame_id));
					last_submit_failure_log_ns = now_ns;
				}
			} else {
				U_LOG_E("Could not find the matching Qiyu frame snapshot or wait for its Vulkan fence");
			}
			if (packet.fence_fd >= 0) {
				close(packet.fence_fd);
			}

			bool log_first_submitted = false;
			bool released_slot = false;
			DirectImageUse released_direct_uses[2]{};
			size_t released_direct_use_count = 0;
			{
				std::lock_guard<std::mutex> lock(g_runtime.mutex);
				OutputSlot &slot = g_runtime.output_slots[packet.slot];
				if (submitted) {
					slot.state = OutputSlotState::InFlight;
					if (!g_runtime.first_frame_submitted) {
						g_runtime.first_frame_submitted = true;
						log_first_submitted = true;
					}
					if (older_slot != kInvalidOutputSlot && older_slot != packet.slot) {
						OutputSlot &retired_slot = g_runtime.output_slots[older_slot];
						retired_slot.state = OutputSlotState::Free;
						// Qiyu exposes no completion fence; retain source images for two later
						// accepted frames.
						released_direct_uses[released_direct_use_count++] =
						    retired_slot.direct_use;
						retired_slot.direct_use = {};
						released_slot = true;
					}
					older_slot = previous_slot;
					previous_slot = packet.slot;
					g_runtime.previous_in_flight_slot = packet.slot;
				} else {
					slot.state = OutputSlotState::Free;
					released_direct_uses[released_direct_use_count++] = slot.direct_use;
					slot.direct_use = {};
					released_slot = true;
				}
			}
			for (size_t i = 0; i < released_direct_use_count; ++i) {
				release_direct_image_use(released_direct_uses[i]);
			}
			if (released_slot) {
				g_runtime.condition.notify_all();
			}
			if (log_first_submitted) {
				U_LOG_I("Qiyu accepted the first %s frame (frame id %lld)",
				        packet.direct ? "direct" : "composed", static_cast<long long>(packet.frame_id));
			}
		}

		if (stale_frames_dropped_since_log > 0) {
			U_LOG_W("Qiyu submit worker dropped stale ready frames=%u", stale_frames_dropped_since_log);
		}

		std::deque<OutputPacket> pending_ready_packets;
		{
			std::lock_guard<std::mutex> lock(g_runtime.mutex);
			g_runtime.output_worker_stage = OutputWorkerStage::EndingVR;
			g_runtime.output_worker_frame_id = -1;
		}
		{
			ScopedJNIEnv scoped_env(g_runtime.vm);
			if (scoped_env.get() == nullptr ||
			    !call_boolean_method(scoped_env.get(), g_runtime.end_vr_method, "nativeEndVR")) {
				U_LOG_E("Qiyu SDK failed to end VR");
			}
		}
		{
			std::lock_guard<std::mutex> lock(g_runtime.mutex);
			pending_ready_packets.swap(g_runtime.ready_output_queue);
			g_runtime.previous_in_flight_slot = kInvalidOutputSlot;
		}
		for (OutputPacket &packet : pending_ready_packets) {
			if (packet.fence_fd >= 0) {
				close(packet.fence_fd);
			}
			if (packet.vk_fence != VK_NULL_HANDLE) {
				wait_for_vulkan_fence(g_runtime.output_vk, packet.vk_fence);
			}
			std::lock_guard<std::mutex> lock(g_runtime.mutex);
			g_runtime.output_slots[packet.slot].state = OutputSlotState::Free;
		}
		destroy_output_gl(display);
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
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		g_runtime.submit_worker_exited = true;
		g_runtime.output_worker_stage = OutputWorkerStage::Idle;
		g_runtime.output_worker_frame_id = -1;
	}
	g_runtime.condition.notify_all();
}

void
destroy_output_slot_vulkan(struct vk_bundle *vk, OutputSlot &slot)
{
	for (OutputImage &image : slot.eyes) {
		if (vk != nullptr) {
			vk_ic_destroy(vk, &image.vkic);
		}
		if (image.buffer != nullptr) {
			AHardwareBuffer_release(image.buffer);
			image.buffer = nullptr;
		}
		image.texture = 0;
		image.egl_image = EGL_NO_IMAGE_KHR;
	}
	slot.state = OutputSlotState::Free;
}

bool
allocate_output_image(struct vk_bundle *vk, uint32_t width, uint32_t height, OutputImage *out_image)
{
	AHardwareBuffer_Desc buffer_description{};
	buffer_description.width = width;
	buffer_description.height = height;
	buffer_description.layers = 1;
	buffer_description.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
	buffer_description.usage =
	    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT;
	if (AHardwareBuffer_allocate(&buffer_description, &out_image->buffer) != 0) {
		U_LOG_E("AHardwareBuffer_allocate failed for a Qiyu eye image");
		return false;
	}

	xrt_swapchain_create_info info{};
	info.bits = static_cast<xrt_swapchain_usage_bits>(XRT_SWAPCHAIN_USAGE_COLOR | XRT_SWAPCHAIN_USAGE_SAMPLED |
	                                                 XRT_SWAPCHAIN_USAGE_MUTABLE_FORMAT);
	info.format = VK_FORMAT_R8G8B8A8_SRGB;
	info.sample_count = 1;
	info.width = width;
	info.height = height;
	info.face_count = 1;
	info.array_size = 1;
	info.mip_count = 1;

	xrt_image_native native_image{};
	native_image.handle = u_graphics_buffer_ref(out_image->buffer);
	const VkResult import_result = vk_ic_from_natives(vk, &info, &native_image, 1, &out_image->vkic);
	u_graphics_buffer_unref(&native_image.handle);
	if (import_result != VK_SUCCESS) {
		U_LOG_E("Could not import a Qiyu AHardwareBuffer into Vulkan");
		AHardwareBuffer_release(out_image->buffer);
		out_image->buffer = nullptr;
		return false;
	}
	return true;
}

bool
driver_init_output(struct vk_bundle *vk, uint32_t width, uint32_t height)
{
	if (vk == nullptr || width == 0 || height == 0) {
		return false;
	}
	{
		std::unique_lock<std::mutex> lock(g_runtime.mutex);
		if (!g_runtime.start_succeeded || !g_runtime.submit_thread.joinable()) {
			return true;
		}
		if (g_runtime.output_initialized) {
			return g_runtime.output_vk == vk && g_runtime.output_width == width &&
			       g_runtime.output_height == height;
		}
		if (g_runtime.output_vk != nullptr) {
			if (g_runtime.output_vk != vk || g_runtime.output_width != width ||
			    g_runtime.output_height != height) {
				U_LOG_E("Qiyu output ring dimensions changed without destroying the previous ring");
				return false;
			}
			g_runtime.output_init_complete = false;
			g_runtime.output_init_succeeded = false;
			g_runtime.output_init_requested = true;
			g_runtime.condition.notify_all();
			g_runtime.condition.wait(
			    lock, [] { return g_runtime.output_init_complete || g_runtime.stop_requested; });
			return g_runtime.output_init_succeeded;
		}
		if (g_runtime.native_fence_sync_available &&
		    (!vk->external.fence_sync_fd || vk->vkGetFenceFdKHR == nullptr)) {
			U_LOG_E("Vulkan device does not support exporting native sync-fd fences");
			return false;
		}
	}

	std::array<OutputSlot, kOutputSlotCount> slots{};
	for (OutputSlot &slot : slots) {
		for (OutputImage &image : slot.eyes) {
			if (!allocate_output_image(vk, width, height, &image)) {
				for (OutputSlot &allocated : slots) {
					destroy_output_slot_vulkan(vk, allocated);
				}
				return false;
			}
		}
	}

	{
		std::unique_lock<std::mutex> lock(g_runtime.mutex);
		if (g_runtime.stop_requested || !g_runtime.submit_thread.joinable()) {
			for (OutputSlot &allocated : slots) {
				destroy_output_slot_vulkan(vk, allocated);
			}
			return false;
		}
		g_runtime.output_slots = slots;
		g_runtime.output_vk = vk;
		g_runtime.output_width = width;
		g_runtime.output_height = height;
		g_runtime.output_init_complete = false;
		g_runtime.output_init_succeeded = false;
		g_runtime.output_init_requested = true;
		g_runtime.condition.notify_all();
		g_runtime.condition.wait(lock,
		                         [] { return g_runtime.output_init_complete || g_runtime.stop_requested; });
		if (!g_runtime.output_init_succeeded) {
			return false;
		}
	}
	U_LOG_I("Qiyu AHardwareBuffer output ring initialized: %ux%u, %zu slots", width, height, kOutputSlotCount);
	U_LOG_W("Qiyu Vulkan/GLES sync support: Vulkan semaphore opaque-fd=%d sync-fd=%d; GLES semaphore-fd=%d; EGL native-fence=%d",
	        vk->external.binary_semaphore_opaque_fd, vk->external.binary_semaphore_sync_fd,
	        g_runtime.gl_semaphore_fd_available, g_runtime.native_fence_sync_available);
	return true;
}

bool
driver_output_enabled(void)
{
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	if (g_runtime.output_init_complete && !g_runtime.output_state_logged) {
		g_runtime.output_state_logged = true;
		U_LOG_W("Qiyu output state: started=%d initialized=%d dimensions=%ux%u",
		        g_runtime.start_succeeded, g_runtime.output_initialized, g_runtime.output_width,
		        g_runtime.output_height);
	}
	return g_runtime.start_succeeded && g_runtime.output_initialized;
}

int32_t
driver_acquire_output_slot(void)
{
	std::unique_lock<std::mutex> lock(g_runtime.mutex);
	if (!g_runtime.start_succeeded || !g_runtime.output_initialized) {
		return kInvalidOutputSlot;
	}
	const auto reserve_free_slot = [] {
		for (size_t i = 0; i < g_runtime.output_slots.size(); ++i) {
			OutputSlot &slot = g_runtime.output_slots[i];
			if (slot.state == OutputSlotState::Free) {
				slot.state = OutputSlotState::Reserved;
				slot.generation = g_runtime.output_generation;
				return static_cast<uint32_t>(i);
			}
		}
		return static_cast<uint32_t>(kOutputSlotCount);
	};
	uint32_t acquired_slot = reserve_free_slot();
	DirectImageUse released_direct_use{};
	bool timed_out = false;
	const auto deadline = std::chrono::steady_clock::now() + kOutputSlotAcquireTimeout;
	while (acquired_slot == kOutputSlotCount && !g_runtime.stop_requested &&
	       g_runtime.start_succeeded && g_runtime.output_initialized) {
		if (!g_runtime.ready_output_queue.empty()) {
			const OutputPacket &stale_packet = g_runtime.ready_output_queue.front();
			if (stale_packet.used_cpu_fence || native_fence_is_signaled(stale_packet.fence_fd)) {
				OutputPacket discarded = stale_packet;
				g_runtime.ready_output_queue.pop_front();
				if (discarded.fence_fd >= 0) {
					close(discarded.fence_fd);
				}
				OutputSlot &slot = g_runtime.output_slots[discarded.slot];
				released_direct_use = slot.direct_use;
				slot.direct_use = {};
				slot.state = OutputSlotState::Reserved;
				slot.generation = g_runtime.output_generation;
				acquired_slot = static_cast<uint32_t>(discarded.slot);
				break;
			}
		}

		if (g_runtime.condition.wait_until(lock, deadline) == std::cv_status::timeout) {
			acquired_slot = reserve_free_slot();
			if (acquired_slot == kOutputSlotCount) {
				timed_out = true;
				break;
			}
			break;
		}
		acquired_slot = reserve_free_slot();
	}

	bool log_timeout = false;
	if (timed_out) {
		const uint64_t now_ns = os_monotonic_get_ns();
		if (now_ns - g_runtime.last_output_slot_timeout_log_ns >= 1000000000) {
			g_runtime.last_output_slot_timeout_log_ns = now_ns;
			log_timeout = true;
		}
	}
	lock.unlock();
	release_direct_image_use(released_direct_use);

	if (log_timeout) {
		U_LOG_E("Timed out waiting for a free Qiyu output slot; skipping the frame");
	}
	return acquired_slot == kOutputSlotCount ? kInvalidOutputSlot : static_cast<int32_t>(acquired_slot);
}

bool
driver_prepare_output_slot(int32_t slot_index, VkCommandBuffer cmd)
{
	if (slot_index < 0 || static_cast<size_t>(slot_index) >= kOutputSlotCount || cmd == VK_NULL_HANDLE) {
		return false;
	}

	struct vk_bundle *vk = nullptr;
	VkImage images[QIYU_OUTPUT_EYE_COUNT] = {};
	bool ever_used = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		if (slot.state != OutputSlotState::Reserved || g_runtime.stop_requested ||
		    slot.generation != g_runtime.output_generation || g_runtime.output_vk == nullptr) {
			return false;
		}
		vk = g_runtime.output_vk;
		ever_used = slot.ever_used;
		for (uint32_t eye = 0; eye < QIYU_OUTPUT_EYE_COUNT; ++eye) {
			images[eye] = slot.eyes[eye].vkic.images[0].handle;
			if (images[eye] == VK_NULL_HANDLE) {
				return false;
			}
		}
	}

	const VkImageSubresourceRange range = {
	    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
	    .baseMipLevel = 0,
	    .levelCount = 1,
	    .baseArrayLayer = 0,
	    .layerCount = 1,
	};
	VkImageMemoryBarrier acquire[QIYU_OUTPUT_EYE_COUNT] = {};
	VkImageMemoryBarrier to_color_attachment[QIYU_OUTPUT_EYE_COUNT] = {};
	for (uint32_t eye = 0; eye < QIYU_OUTPUT_EYE_COUNT; ++eye) {
		acquire[eye] = {
		    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		    .srcAccessMask = 0,
		    .dstAccessMask = 0,
		    .oldLayout = ever_used ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
		    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
		    .dstQueueFamilyIndex = vk->main_queue->family_index,
		    .image = images[eye],
		    .subresourceRange = range,
		};
		to_color_attachment[eye] = {
		    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		    .srcAccessMask = 0,
		    .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		    .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .image = images[eye],
		    .subresourceRange = range,
		};
	}
	vk->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                         0, 0, nullptr, 0, nullptr, QIYU_OUTPUT_EYE_COUNT, acquire);
	vk->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                         0, 0, nullptr, 0, nullptr, QIYU_OUTPUT_EYE_COUNT, to_color_attachment);
	return true;
}

bool
driver_submit_output_packet(
    int32_t slot_index, int64_t frame_id, bool direct, AHardwareBuffer *direct_buffer, bool srgb, bool flip_y)
{
	if (slot_index < 0 || static_cast<size_t>(slot_index) >= kOutputSlotCount) {
		return false;
	}

	struct vk_bundle *vk = nullptr;
	bool use_native_fence = false;
	bool slot_valid = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		slot_valid = slot.state == OutputSlotState::Reserved &&
		             slot.generation == g_runtime.output_generation && g_runtime.output_vk != nullptr;
		if (slot_valid) {
			vk = g_runtime.output_vk;
			use_native_fence = g_runtime.native_fence_sync_available;
			if (!direct) {
				slot.ever_used = true;
			}
		}
	}
	if (!slot_valid) {
		driver_cancel_output_slot(slot_index);
		return false;
	}

	const VkExportFenceCreateInfo external_info = {
	    .sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
	    .handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
	};
	const VkFenceCreateInfo create_info = {
	    .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
	    .pNext = use_native_fence ? &external_info : nullptr,
	};
	VkFence fence = VK_NULL_HANDLE;
	VkResult result = vk->vkCreateFence(vk->device, &create_info, nullptr, &fence);
	if (result != VK_SUCCESS) {
		U_LOG_E("Could not create Qiyu output fence: %d", result);
		driver_cancel_output_slot(slot_index);
		return false;
	}

	const VkSubmitInfo completion_submit = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	};
	vk_queue_lock(vk->main_queue);
	result = vk->vkQueueSubmit(vk->main_queue->queue, 1, &completion_submit, fence);
	vk_queue_unlock(vk->main_queue);
	if (result != VK_SUCCESS) {
		U_LOG_E("Could not submit Qiyu output fence: %d", result);
		vk->vkDestroyFence(vk->device, fence, nullptr);
		driver_cancel_output_slot(slot_index);
		return false;
	}

	int fence_fd = -1;
	VkFence queued_vk_fence = VK_NULL_HANDLE;
	if (use_native_fence) {
		const VkFenceGetFdInfoKHR get_fd_info = {
		    .sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
		    .fence = fence,
		    .handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
		};
		result = vk->vkGetFenceFdKHR(vk->device, &get_fd_info, &fence_fd);
	}
	if (use_native_fence && result == VK_SUCCESS && fence_fd >= 0) {
		vk->vkDestroyFence(vk->device, fence, nullptr);
	} else {
		if (use_native_fence) {
			U_LOG_W("Could not export Qiyu output fence; deferring the CPU wait to the submit thread");
		}
		queued_vk_fence = fence;
	}

	bool queued = false;
	bool release_reserved_slot = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		if (slot.state != OutputSlotState::Reserved || g_runtime.stop_requested ||
		    slot.generation != g_runtime.output_generation) {
			release_reserved_slot = slot.state == OutputSlotState::Reserved;
		} else {
			const FrameSnapshot *snapshot = nullptr;
			for (const FrameSnapshot &candidate : g_runtime.snapshots) {
				if (candidate.frame_id == frame_id) {
					snapshot = &candidate;
					break;
				}
			}
			if (snapshot == nullptr) {
				release_reserved_slot = true;
				U_LOG_E("No predicted Qiyu pose snapshot for submitted frame %lld",
				        static_cast<long long>(frame_id));
			} else {
				OutputPacket packet{};
				packet.slot = slot_index;
				packet.frame_id = frame_id;
				packet.fence_fd = fence_fd;
				packet.vk_fence = queued_vk_fence;
				packet.direct = direct;
				packet.direct_buffer = direct_buffer;
				packet.srgb = srgb;
				packet.flip_y = flip_y;
				packet.snapshot = *snapshot;
				g_runtime.output_queue.push_back(packet);
				if (!g_runtime.first_output_packet_queued) {
					g_runtime.first_output_packet_queued = true;
					U_LOG_W("Compositor queued its first Qiyu output packet (frame id %lld)",
					        static_cast<long long>(frame_id));
				}
				slot.state = OutputSlotState::Ready;
				fence_fd = -1;
				queued_vk_fence = VK_NULL_HANDLE;
				queued = true;
			}
		}
	}
	if (fence_fd >= 0) {
		if (!queued && queued_vk_fence == VK_NULL_HANDLE &&
		    !wait_for_native_fence_fd(fence_fd, static_cast<int>(kOutputSlotAcquireTimeout.count()))) {
			U_LOG_E("Could not safely recycle Qiyu output slot %d after dropping its frame", slot_index);
			release_reserved_slot = false;
		}
		close(fence_fd);
		fence_fd = -1;
	}
	if (queued_vk_fence != VK_NULL_HANDLE) {
		if (!wait_for_vulkan_fence(vk, queued_vk_fence)) {
			release_reserved_slot = false;
		}
		queued_vk_fence = VK_NULL_HANDLE;
	}
	if (!queued) {
		if (release_reserved_slot) {
			driver_cancel_output_slot(slot_index);
		}
		return false;
	}
	g_runtime.condition.notify_all();
	return true;
}

bool
driver_submit_output_slot(int32_t slot_index, int64_t frame_id)
{
	return driver_submit_output_packet(slot_index, frame_id, false, nullptr, false, false);
}

bool
driver_submit_direct_projection(
    xrt_swapchain *swapchain,
    uint32_t image_index,
    int64_t frame_id,
    VkFormat format,
    const xrt_fov fovs[2],
    bool flip_y)
{
	auto reject = [](const char *reason) {
		static const char *last_reason = nullptr;
		if (reason != last_reason) {
			U_LOG_W("Qiyu direct projection rejected: %s", reason);
			last_reason = reason;
		}
		return false;
	};
	if (swapchain == nullptr || fovs == nullptr || image_index >= swapchain->image_count ||
	    (format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_R8G8B8A8_SRGB)) {
		return reject("invalid swapchain, image index, or format");
	}
	const bool srgb = format == VK_FORMAT_R8G8B8A8_SRGB;
	bool egl_srgb_image_available = false;

	qiyu_DeviceInfo device_info{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		egl_srgb_image_available = g_runtime.egl_srgb_image_available;
		if (!g_runtime.output_initialized || g_runtime.image_target_texture_storage == nullptr ||
		    (srgb && !egl_srgb_image_available)) {
			return reject("output is unavailable or requested color space is unsupported");
		}
		device_info = g_runtime.device_info;
	}
	static bool logged_direct_path_colorspace = false;
	if (!logged_direct_path_colorspace) {
		U_LOG_W("DIRECT_PATH_COLORSPACE: VkFormat=%d srgb=%d egl_srgb_available=%d",
		        static_cast<int>(format), srgb, egl_srgb_image_available);
		logged_direct_path_colorspace = true;
	}

	const qiyu_ViewFrustum *frusta[] = {&device_info.frustumLeftEye, &device_info.frustumRightEye};
	constexpr float fov_tolerance = 0.001f;
	for (uint32_t eye = 0; eye < 2; ++eye) {
		const qiyu_ViewFrustum &frustum = *frusta[eye];
		if (!std::isfinite(frustum.near) || frustum.near <= 0.0f || !std::isfinite(frustum.left) ||
		    !std::isfinite(frustum.right) || !std::isfinite(frustum.top) || !std::isfinite(frustum.bottom)) {
			return reject("device frustum is invalid");
		}
		const float expected[] = {std::atan2(frustum.left, frustum.near),
		                          std::atan2(frustum.right, frustum.near),
		                          std::atan2(frustum.top, frustum.near),
		                          std::atan2(frustum.bottom, frustum.near)};
		const float actual[] = {
		    fovs[eye].angle_left, fovs[eye].angle_right, fovs[eye].angle_up, fovs[eye].angle_down};
		for (uint32_t angle = 0; angle < 4; ++angle) {
			if (!std::isfinite(actual[angle]) || std::fabs(actual[angle] - expected[angle]) > fov_tolerance) {
				static bool logged_fov_mismatch = false;
				if (!logged_fov_mismatch) {
					U_LOG_W("Qiyu direct projection FOV mismatch: eye=%u angle=%u app=%.5f device=%.5f",
					        eye, angle, actual[angle], expected[angle]);
					logged_fov_mismatch = true;
				}
				return reject("projection FOV does not match device frustum");
			}
		}
	}

	auto *native_swapchain = reinterpret_cast<xrt_swapchain_native *>(swapchain);
	AHardwareBuffer *buffer = native_swapchain->images[image_index].handle;
	static bool logged_direct_path_ahb = false;
	if (!logged_direct_path_ahb) {
		U_LOG_W("DIRECT_PATH_AHB: image_index=%u handle=%p", image_index, static_cast<void *>(buffer));
		logged_direct_path_ahb = true;
	}
	if (buffer == nullptr) {
		return reject("swapchain image has no AHardwareBuffer");
	}
	AHardwareBuffer_Desc desc{};
	AHardwareBuffer_describe(buffer, &desc);
	if (desc.layers != 2 || desc.format != AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM ||
	    (desc.usage & AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE) == 0 ||
	    (desc.usage & AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT) != 0) {
		return reject("swapchain AHardwareBuffer format, layers, or usage is unsupported");
	}

	const int32_t slot_index = driver_acquire_output_slot();
	if (slot_index < 0) {
		return reject("no Qiyu output slot is available");
	}

	DirectImageUse direct_use{};
	xrt_swapchain_reference(&direct_use.swapchain, swapchain);
	direct_use.image_index = image_index;
	if (xrt_swapchain_inc_image_use(swapchain, image_index) != XRT_SUCCESS) {
		xrt_swapchain_reference(&direct_use.swapchain, nullptr);
		driver_cancel_output_slot(slot_index);
		return reject("could not retain swapchain image");
	}

	bool retained = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		if (slot.state == OutputSlotState::Reserved && slot.generation == g_runtime.output_generation &&
		    slot.direct_use.swapchain == nullptr && !g_runtime.stop_requested) {
			slot.direct_use = direct_use;
			direct_use = {};
			retained = true;
		}
	}
	if (!retained) {
		release_direct_image_use(direct_use);
		driver_cancel_output_slot(slot_index);
		return reject("could not retain swapchain image in the Qiyu output slot");
	}

	if (!driver_submit_output_packet(slot_index, frame_id, true, buffer, srgb, flip_y)) {
		return reject("could not queue direct frame for Qiyu");
	}
	return true;
}

void
driver_cancel_output_slot(int32_t slot_index)
{
	if (slot_index < 0 || static_cast<size_t>(slot_index) >= kOutputSlotCount) {
		return;
	}
	bool released_slot = false;
	DirectImageUse direct_use{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		OutputSlot &slot = g_runtime.output_slots[slot_index];
		if (slot.state == OutputSlotState::Reserved) {
			slot.state = OutputSlotState::Free;
			direct_use = slot.direct_use;
			slot.direct_use = {};
			released_slot = true;
		}
	}
	release_direct_image_use(direct_use);
	if (released_slot) {
		g_runtime.condition.notify_all();
	}
}

void
driver_stop_vr_locked(bool clear_surface_pause)
{
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		++g_runtime.output_generation;
		if (clear_surface_pause) {
			g_runtime.surface_paused = false;
		}
		if (!g_runtime.submit_thread.joinable() && !g_runtime.fence_thread.joinable()) {
			g_runtime.start_complete = false;
			g_runtime.start_succeeded = false;
			g_runtime.output_initialized = false;
			return;
		}
		g_runtime.stop_requested = true;
	}
	g_runtime.condition.notify_all();

	const auto wait_started = std::chrono::steady_clock::now();
	{
		std::unique_lock<std::mutex> lock(g_runtime.mutex);
		const auto workers_exited = [] {
			return (!g_runtime.submit_thread.joinable() || g_runtime.submit_worker_exited) &&
			       (!g_runtime.fence_thread.joinable() || g_runtime.fence_worker_exited);
		};
		while (!workers_exited()) {
			if (g_runtime.condition.wait_for(lock, std::chrono::milliseconds(500)) != std::cv_status::timeout ||
			    workers_exited()) {
				continue;
			}
			const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                            std::chrono::steady_clock::now() - wait_started)
			                            .count();
			const OutputWorkerStage submit_stage = g_runtime.output_worker_stage;
			const int64_t submit_frame_id = g_runtime.output_worker_frame_id;
			const OutputWorkerStage fence_stage = g_runtime.fence_worker_stage;
			const int64_t fence_frame_id = g_runtime.fence_worker_frame_id;
			lock.unlock();
			U_LOG_W(
			    "Qiyu worker shutdown still waiting after %lld ms: submit_stage=%d frame=%lld "
			    "fence_stage=%d frame=%lld",
			    static_cast<long long>(elapsed_ms), static_cast<int>(submit_stage),
			    static_cast<long long>(submit_frame_id), static_cast<int>(fence_stage),
			    static_cast<long long>(fence_frame_id));
			lock.lock();
		}
	}

	if (g_runtime.submit_thread.joinable()) {
		g_runtime.submit_thread.join();
	}
	if (g_runtime.fence_thread.joinable()) {
		g_runtime.fence_thread.join();
	}

	std::array<DirectImageUse, kOutputSlotCount> direct_uses{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		g_runtime.start_complete = false;
		g_runtime.start_succeeded = false;
		g_runtime.output_initialized = false;
		g_runtime.native_fence_sync_available = false;
		g_runtime.output_init_requested = false;
		g_runtime.output_init_complete = false;
		g_runtime.output_init_succeeded = false;
		for (OutputPacket &packet : g_runtime.output_queue) {
			if (packet.fence_fd >= 0) {
				close(packet.fence_fd);
			}
		}
		for (OutputPacket &packet : g_runtime.ready_output_queue) {
			if (packet.fence_fd >= 0) {
				close(packet.fence_fd);
			}
		}
		g_runtime.output_queue.clear();
		g_runtime.ready_output_queue.clear();
		g_runtime.output_worker_stage = OutputWorkerStage::Idle;
		g_runtime.output_worker_frame_id = -1;
		g_runtime.fence_worker_stage = OutputWorkerStage::Idle;
		g_runtime.fence_worker_frame_id = -1;
		g_runtime.previous_in_flight_slot = kInvalidOutputSlot;
		for (size_t i = 0; i < g_runtime.output_slots.size(); ++i) {
			OutputSlot &slot = g_runtime.output_slots[i];
			direct_uses[i] = slot.direct_use;
			slot.direct_use = {};
			if (slot.state != OutputSlotState::Reserved) {
				slot.state = OutputSlotState::Free;
			}
		}
	}
	for (DirectImageUse &use : direct_uses) {
		release_direct_image_use(use);
	}
}

void
driver_destroy_output(void)
{
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	struct vk_bundle *vk = nullptr;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		g_runtime.stop_requested = true;
		vk = g_runtime.output_vk;
	}
	g_runtime.condition.notify_all();
	if (vk != nullptr) {
		const VkResult result = vk->vkDeviceWaitIdle(vk->device);
		if (result != VK_SUCCESS) {
			U_LOG_E("vkDeviceWaitIdle failed while destroying the Qiyu output ring: %d", result);
		}
	}
	driver_stop_vr_locked(true);

	std::array<OutputSlot, kOutputSlotCount> slots{};
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		slots = g_runtime.output_slots;
		g_runtime.output_slots = {};
		for (OutputPacket &packet : g_runtime.output_queue) {
			if (packet.fence_fd >= 0) {
				close(packet.fence_fd);
			}
		}
		g_runtime.output_queue.clear();
		g_runtime.output_vk = nullptr;
		g_runtime.output_initialized = false;
		g_runtime.native_fence_sync_available = false;
		g_runtime.gl_semaphore_available = false;
		g_runtime.gl_semaphore_fd_available = false;
		g_runtime.output_init_requested = false;
		g_runtime.output_init_complete = false;
		g_runtime.output_init_succeeded = false;
		g_runtime.output_width = 0;
		g_runtime.output_height = 0;
		g_runtime.previous_in_flight_slot = kInvalidOutputSlot;
	}
	for (OutputSlot &slot : slots) {
		destroy_output_slot_vulkan(vk, slot);
	}
}

void
device_released()
{
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	bool release_sdk = false;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		if (g_runtime.device_count > 0) {
			--g_runtime.device_count;
		}
		release_sdk = g_runtime.device_count == 0 && g_runtime.initialized;
	}
	if (release_sdk) {
		driver_stop_vr_locked(true);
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
	int64_t selected_delta_ns = INT64_MAX;
	bool used_snapshot = false;
	const char *pose_source = "snapshot";
	float prediction_ms = -1.0f;
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		const FrameSnapshot *best = nullptr;
		for (const FrameSnapshot &snapshot : g_runtime.snapshots) {
			if (snapshot.frame_id < 0) {
				continue;
			}
			const int64_t delta = std::llabs(snapshot.display_time_ns - at_timestamp_ns);
			if (delta < selected_delta_ns) {
				best = &snapshot;
				selected_delta_ns = delta;
			}
		}

		const int64_t snapshot_prediction_delta_ns =
		    best == nullptr || best->head_pose.expectedDisplayTimeNs == 0
		        ? INT64_MAX
		        : std::llabs(static_cast<int64_t>(best->head_pose.expectedDisplayTimeNs) - at_timestamp_ns);
		if (best != nullptr && selected_delta_ns <= 1000000 && snapshot_prediction_delta_ns <= 1000000) {
			pose_state = best->head_pose;
			used_snapshot = true;
		} else if (g_runtime.initialized) {
			ScopedJNIEnv scoped_env(g_runtime.vm);
			JNIEnv *env = scoped_env.get();
			if (env == nullptr) {
				return XRT_ERROR_POSE_NOT_ACTIVE;
			}
			const int64_t now_ns = static_cast<int64_t>(os_monotonic_get_ns());
			const int64_t prediction_offset_ns = at_timestamp_ns > now_ns ? at_timestamp_ns - now_ns : 0;
			prediction_ms = static_cast<float>(prediction_offset_ns) / 1000000.0f;
			pose_source = "predict";
			if (!std::isfinite(prediction_ms) || prediction_ms > 1000.0f ||
			    !predict_head_pose(env, prediction_ms, &pose_state)) {
				if (best == nullptr) {
					return XRT_ERROR_POSE_NOT_ACTIVE;
				}
				pose_state = best->head_pose;
				pose_source = "snapshot-fallback";
				static uint64_t last_snapshot_fallback_log_ns = 0;
				const uint64_t now_log_ns = os_monotonic_get_ns();
				if (now_log_ns - last_snapshot_fallback_log_ns >= 1000000000) {
					U_LOG_W("Qiyu pose prediction failed; using nearest snapshot %lld ns from target",
					        static_cast<long long>(selected_delta_ns));
					last_snapshot_fallback_log_ns = now_log_ns;
				}
			}
		} else {
			if (best == nullptr) {
				return XRT_ERROR_POSE_NOT_ACTIVE;
			}
			pose_state = best->head_pose;
		}

		head_pose_from_qiyu(pose_state.pose, out_relation->pose);
		out_relation->pose.position.y += g_runtime.tracking_height_correction.load(std::memory_order_acquire);
		static uint64_t last_pose_lookup_log_ns = 0;
		const uint64_t now_log_ns = os_monotonic_get_ns();
		if (now_log_ns - last_pose_lookup_log_ns >= 250000000) {
			const qiyu_Quaternion &raw = pose_state.pose.rotation;
			const xrt_quat &converted = out_relation->pose.orientation;
			U_LOG_W("Qiyu pose target=%lld source=%s pred_ms=%.3f snapshot_delta_ns=%lld pose_ns=%llu "
			        "fetch_ns=%llu expected_ns=%llu raw_p=(%.3f,%.3f,%.3f) xr_p=(%.3f,%.3f,%.3f) "
			        "height_correction=%.3f raw_q=(%.5f,%.5f,%.5f,%.5f) xr_q=(%.5f,%.5f,%.5f,%.5f)",
			        static_cast<long long>(at_timestamp_ns), used_snapshot ? "snapshot" : pose_source, prediction_ms,
			        static_cast<long long>(selected_delta_ns),
			        static_cast<unsigned long long>(pose_state.poseTimeStampNs),
			        static_cast<unsigned long long>(pose_state.poseFetchTimeNs),
			        static_cast<unsigned long long>(pose_state.expectedDisplayTimeNs), pose_state.pose.position.x,
			        pose_state.pose.position.y, pose_state.pose.position.z, out_relation->pose.position.x,
			        out_relation->pose.position.y, out_relation->pose.position.z,
			        g_runtime.tracking_height_correction.load(std::memory_order_relaxed), raw.x, raw.y, raw.z, raw.w,
			        converted.x, converted.y, converted.z, converted.w);
			last_pose_lookup_log_ns = now_log_ns;
		}
	}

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
		case XRT_INPUT_TOUCH_SYSTEM_CLICK:
		case XRT_INPUT_TOUCH_THUMBREST_TOUCH: input.value.boolean = false; break;
		case XRT_INPUT_TOUCH_TRIGGER_VALUE: input.value.vec1.x = data.triggerForce; break;
		case XRT_INPUT_TOUCH_SQUEEZE_VALUE: input.value.vec1.x = data.gripForce; break;
		case XRT_INPUT_TOUCH_THUMBSTICK: input.value.vec2 = {data.joyStickPos.x, data.joyStickPos.y}; break;
		case XRT_INPUT_TOUCH_THUMBSTICK_TOUCH:
			input.value.boolean = (data.buttonTouch & BT_JoyStick) != 0;
			break;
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
controller_set_output(xrt_device *xdev, xrt_output_name name, const xrt_output_value *value)
{
	auto *controller = reinterpret_cast<QiyuController *>(xdev);
	if (name != XRT_OUTPUT_NAME_TOUCH_HAPTIC || value->type != XRT_OUTPUT_VALUE_TYPE_VIBRATION) {
		return XRT_ERROR_OUTPUT_UNSUPPORTED;
	}
	if (!std::isfinite(value->vibration.amplitude)) {
		return XRT_ERROR_INVALID_ARGUMENT;
	}
	const float amplitude = std::clamp(value->vibration.amplitude, 0.0f, 1.0f);
	const float requested_duration =
	    value->vibration.duration_ns > 0 ? static_cast<float>(value->vibration.duration_ns) / 1.0e9f : 0.1f;
	const float duration = std::clamp(requested_duration, 0.0f, 4.0f);
	const auto mask = controller->left ? qiyu_ControllerMask::CM_Left : qiyu_ControllerMask::CM_Right;
	return start_controller_vibration(mask, amplitude, duration) ? XRT_SUCCESS : XRT_ERROR_OUTPUT_UNSUPPORTED;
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
	out_relation->pose.position.y += g_runtime.tracking_height_correction.load(std::memory_order_acquire);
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

bool
driver_start_vr_locked(ANativeWindow *window)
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

	const bool rebuild_output_gl = g_runtime.output_vk != nullptr;
	ANativeWindow_acquire(window);
	g_runtime.stop_requested = false;
	g_runtime.start_complete = false;
	g_runtime.start_succeeded = false;
	g_runtime.tracking_height_correction.store(0.0f, std::memory_order_release);
	g_runtime.submit_worker_exited = false;
	g_runtime.fence_worker_exited = true;
	g_runtime.first_frame_submitted = false;
	g_runtime.first_output_packet_queued = false;
	g_runtime.first_output_packet_received = false;
	g_runtime.first_output_fence_wait_logged = false;
	g_runtime.first_output_fence_wait_completed = false;
	g_runtime.first_qiyu_submit_started = false;
	g_runtime.first_qiyu_submit_returned = false;
	g_runtime.output_worker_stage = OutputWorkerStage::Idle;
	g_runtime.output_worker_frame_id = -1;
	g_runtime.fence_worker_stage = OutputWorkerStage::Idle;
	g_runtime.fence_worker_frame_id = -1;
	g_runtime.last_output_slot_timeout_log_ns = 0;
	g_runtime.last_stale_output_log_ns = 0;
	if (rebuild_output_gl) {
		g_runtime.output_initialized = false;
		g_runtime.output_init_requested = true;
		g_runtime.output_init_complete = false;
		g_runtime.output_init_succeeded = false;
	}
	try {
		g_runtime.submit_thread = std::thread(qiyu_worker, window);
	} catch (const std::system_error &error) {
		ANativeWindow_release(window);
		g_runtime.submit_worker_exited = true;
		g_runtime.output_init_requested = false;
		U_LOG_E("Could not start Qiyu worker thread: %s", error.what());
		return false;
	}
	g_runtime.condition.wait(lock, [] { return g_runtime.start_complete; });
	if (!g_runtime.start_succeeded) {
		lock.unlock();
		driver_stop_vr_locked(false);
		return false;
	}

	g_runtime.fence_worker_exited = false;
	try {
		g_runtime.fence_thread = std::thread(qiyu_fence_worker);
	} catch (const std::system_error &error) {
		g_runtime.fence_worker_exited = true;
		g_runtime.stop_requested = true;
		lock.unlock();
		g_runtime.condition.notify_all();
		driver_stop_vr_locked(false);
		U_LOG_E("Could not start Qiyu fence worker thread: %s", error.what());
		return false;
	}

	if (rebuild_output_gl) {
		g_runtime.condition.wait(lock,
		                         [] { return g_runtime.output_init_complete || g_runtime.stop_requested; });
		if (!g_runtime.output_init_succeeded) {
			lock.unlock();
			driver_stop_vr_locked(false);
			return false;
		}
	}
	g_runtime.surface_paused = false;
	return true;
}

void
controller_destroy(xrt_device *xdev)
{
	device_released();
	u_device_free(xdev);
}

} // namespace

extern "C" bool
qiyu_driver_init_output(struct vk_bundle *vk, uint32_t width, uint32_t height)
{
	return driver_init_output(vk, width, height);
}

extern "C" bool
qiyu_driver_output_enabled(void)
{
	return driver_output_enabled();
}

extern "C" int32_t
qiyu_driver_acquire_output_slot(void)
{
	return driver_acquire_output_slot();
}

extern "C" bool
qiyu_driver_prepare_output_slot(int32_t slot, VkCommandBuffer cmd)
{
	return driver_prepare_output_slot(slot, cmd);
}

extern "C" VkImage
qiyu_driver_get_output_image(int32_t slot, uint32_t eye)
{
	if (slot < 0 || static_cast<size_t>(slot) >= kOutputSlotCount || eye >= QIYU_OUTPUT_EYE_COUNT) {
		return VK_NULL_HANDLE;
	}
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	if (!g_runtime.output_initialized) {
		return VK_NULL_HANDLE;
	}
	return g_runtime.output_slots[slot].eyes[eye].vkic.images[0].handle;
}

extern "C" bool
qiyu_driver_submit_output_slot(int32_t slot, int64_t frame_id)
{
	return driver_submit_output_slot(slot, frame_id);
}

extern "C" bool
qiyu_driver_submit_direct_projection(
    xrt_swapchain *swapchain,
    uint32_t image_index,
    int64_t frame_id,
    VkFormat format,
    const xrt_fov fovs[2],
    bool flip_y)
{
	static bool logged_direct_path_driver_try = false;
	if (!logged_direct_path_driver_try) {
		U_LOG_W("DIRECT_PATH_DRIVER_TRY: swapchain=%p image_index=%u",
		        static_cast<void *>(swapchain), image_index);
		logged_direct_path_driver_try = true;
	}
	const bool result = driver_submit_direct_projection(swapchain, image_index, frame_id, format, fovs, flip_y);
	static bool logged_direct_path_result = false;
	if (!logged_direct_path_result) {
		U_LOG_W("DIRECT_PATH_RESULT: ret=%d", result);
		logged_direct_path_result = true;
	}
	return result;
}

extern "C" void
qiyu_driver_cancel_output_slot(int32_t slot)
{
	driver_cancel_output_slot(slot);
}

extern "C" void
qiyu_driver_destroy_output(void)
{
	driver_destroy_output();
}

extern "C" bool
qiyu_driver_start_vr(ANativeWindow *window)
{
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	return driver_start_vr_locked(window);
}

extern "C" void
qiyu_driver_pause_vr(void)
{
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		if (!g_runtime.initialized) {
			return;
		}
		g_runtime.surface_paused = true;
	}
	driver_stop_vr_locked(false);
}

extern "C" bool
qiyu_driver_resume_vr(ANativeWindow *window)
{
	if (window == nullptr) {
		return false;
	}
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		if (!g_runtime.surface_paused) {
			return true;
		}
	}
	return driver_start_vr_locked(window);
}

extern "C" void
qiyu_driver_stop_vr()
{
	std::lock_guard<std::mutex> lifecycle_lock(g_runtime.lifecycle_mutex);
	driver_stop_vr_locked(true);
}

extern "C" bool
qiyu_driver_capture_frame(int64_t frame_id,
                          int64_t desired_present_time_ns,
                          int64_t frame_period_ns,
                          int64_t *inout_predicted_display_time_ns,
                          int64_t *out_present_to_display_offset_ns)
{
	std::lock_guard<std::mutex> lock(g_runtime.mutex);
	if (inout_predicted_display_time_ns == nullptr || out_present_to_display_offset_ns == nullptr) {
		return false;
	}

	auto fallback = [&](const char *reason) {
		const uint64_t now_ns = os_monotonic_get_ns();
		int64_t display_time_ns = *inout_predicted_display_time_ns;
		if (display_time_ns <= 0) {
			const int64_t period_ns = frame_period_ns > 0 ? frame_period_ns : 1;
			display_time_ns = now_ns <= static_cast<uint64_t>(INT64_MAX - period_ns)
			                      ? static_cast<int64_t>(now_ns) + period_ns
			                      : INT64_MAX;
		}

		FrameSnapshot snapshot{};
		snapshot.frame_id = frame_id;
		snapshot.display_time_ns = display_time_ns;
		snapshot.prediction_ms =
		    display_time_ns > static_cast<int64_t>(now_ns)
		        ? static_cast<float>(display_time_ns - static_cast<int64_t>(now_ns)) / 1000000.0f
		        : 0.0f;
		snapshot.head_pose.pose.rotation.w = 1.0f;
		const FrameSnapshot *latest = nullptr;
		for (const FrameSnapshot &candidate : g_runtime.snapshots) {
			if (candidate.frame_id >= 0 && (latest == nullptr || candidate.frame_id > latest->frame_id)) {
				latest = &candidate;
			}
		}
		if (latest != nullptr) {
			snapshot.head_pose = latest->head_pose;
		}
		g_runtime.snapshots[g_runtime.snapshot_index++ % kSnapshotCount] = snapshot;
		*inout_predicted_display_time_ns = display_time_ns;
		*out_present_to_display_offset_ns =
		    desired_present_time_ns > 0 ? display_time_ns - desired_present_time_ns : 0;

		static uint64_t last_fallback_log_ns = 0;
		if (now_ns - last_fallback_log_ns >= 1000000000) {
			U_LOG_W("Using fallback Qiyu frame prediction for frame %lld: %s",
			        static_cast<long long>(frame_id), reason);
			last_fallback_log_ns = now_ns;
		}
		return true;
	};

	if (!g_runtime.initialized) {
		return fallback("runtime not initialized");
	}

	static bool logged_device_frusta = false;
	if (!logged_device_frusta) {
		const qiyu_ViewFrustum *frusta[] = {&g_runtime.device_info.frustumLeftEye, &g_runtime.device_info.frustumRightEye};
		for (uint32_t eye = 0; eye < 2; ++eye) {
			const qiyu_ViewFrustum &f = *frusta[eye];
			if (f.near <= 0.0f) {
				U_LOG_E("Qiyu returned an invalid frustum while capturing the first frame");
				break;
			}
			U_LOG_W("Qiyu eye %u frustum raw=(%.4f,%.4f,%.4f,%.4f; near=%.4f) fov=(%.4f,%.4f,%.4f,%.4f)",
			        eye, f.left, f.right, f.top, f.bottom, f.near, std::atan2(f.left, f.near),
			        std::atan2(f.right, f.near), std::atan2(f.top, f.near), std::atan2(f.bottom, f.near));
		}
		logged_device_frusta = true;
	}

	ScopedJNIEnv scoped_env(g_runtime.vm);
	JNIEnv *env = scoped_env.get();
	if (env == nullptr) {
		return fallback("JNI environment unavailable");
	}
	if (desired_present_time_ns <= 0 || frame_period_ns <= 0) {
		return fallback("invalid Monado frame timing");
	}

	const int64_t target_display_time_ns = *inout_predicted_display_time_ns;
	if (target_display_time_ns <= 0) {
		return fallback("invalid Monado display target");
	}

	// Use the adjusted frame target supplied by the compositor for pose prediction.
	const uint64_t prediction_reference_ns = os_monotonic_get_ns();
	const uint64_t target_ns = static_cast<uint64_t>(target_display_time_ns);
	const uint64_t prediction_offset_ns =
	    target_ns > prediction_reference_ns ? target_ns - prediction_reference_ns : 0;
	if (prediction_offset_ns > 1000000000) {
		return fallback("Monado prediction horizon exceeds one second");
	}
	const float prediction_ms = static_cast<float>(prediction_offset_ns) / 1000000.0f;
	const int64_t present_to_display_offset_ns = target_display_time_ns - desired_present_time_ns;
	static uint64_t last_display_prediction_log_ns = 0;
	if (prediction_reference_ns - last_display_prediction_log_ns >= 250000000) {
		float qiyu_display_time_ms = 0.0f;
		if (predict_display_time(env, &qiyu_display_time_ms)) {
			const double monotonic_time_ms = static_cast<double>(prediction_reference_ns) / 1000000.0;
			const double target_ms = static_cast<double>(target_ns) / 1000000.0;
			const double qiyu_minus_monotonic_ms = static_cast<double>(qiyu_display_time_ms) - monotonic_time_ms;
			const double qiyu_minus_target_lead_ms = static_cast<double>(qiyu_display_time_ms) - prediction_ms;
			U_LOG_W("Qiyu display-time diagnostic raw_ms=%.3f monotonic_ms=%.3f target_ms=%.3f "
			        "target_lead_ms=%.3f raw_minus_monotonic_ms=%.3f raw_minus_target_lead_ms=%.3f",
			        qiyu_display_time_ms, monotonic_time_ms, target_ms, prediction_ms, qiyu_minus_monotonic_ms,
			        qiyu_minus_target_lead_ms);
		} else {
			U_LOG_W("Qiyu display-time diagnostic call failed; keeping Monado frame target");
		}
		last_display_prediction_log_ns = prediction_reference_ns;
	}

	qiyu_HeadPoseState head_pose{};
	if (!predict_head_pose(env, prediction_ms, &head_pose)) {
		return fallback("Qiyu head-pose prediction failed");
	}

	FrameSnapshot &snapshot = g_runtime.snapshots[g_runtime.snapshot_index++ % kSnapshotCount];
	snapshot.frame_id = frame_id;
	snapshot.display_time_ns = target_display_time_ns;
	snapshot.prediction_ms = prediction_ms;
	snapshot.head_pose = head_pose;

	static uint64_t last_pose_sample_log_ns = 0;
	if (prediction_reference_ns - last_pose_sample_log_ns >= 250000000) {
		const qiyu_Quaternion &q = head_pose.pose.rotation;
		U_LOG_W("Qiyu pose sample frame=%lld predict_ms=%.2f target_ns=%lld present_offset_ms=%.2f "
		        "pose_ns=%llu fetch_ns=%llu expected_ns=%llu status=0x%x q=(%.5f,%.5f,%.5f,%.5f)",
		        static_cast<long long>(frame_id), prediction_ms, static_cast<long long>(target_display_time_ns),
		        static_cast<double>(present_to_display_offset_ns) / 1000000.0,
		        static_cast<unsigned long long>(head_pose.poseTimeStampNs),
		        static_cast<unsigned long long>(head_pose.poseFetchTimeNs),
		        static_cast<unsigned long long>(head_pose.expectedDisplayTimeNs), head_pose.poseStatus, q.x, q.y, q.z,
		        q.w);
		last_pose_sample_log_ns = prediction_reference_ns;
	}
	*out_present_to_display_offset_ns = present_to_display_offset_ns;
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
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		++g_runtime.device_count;
	}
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
	hmd->base.hmd->screens[0].nominal_frame_interval_ns = 1000000000ULL / 72;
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
	    XRT_INPUT_TOUCH_THUMBSTICK_TOUCH, XRT_INPUT_TOUCH_THUMBSTICK, XRT_INPUT_TOUCH_THUMBREST_TOUCH,
	    XRT_INPUT_TOUCH_GRIP_POSE, XRT_INPUT_TOUCH_AIM_POSE};
	const xrt_input_name right_inputs[] = {
	    XRT_INPUT_TOUCH_A_CLICK,       XRT_INPUT_TOUCH_A_TOUCH,       XRT_INPUT_TOUCH_B_CLICK,
	    XRT_INPUT_TOUCH_B_TOUCH,       XRT_INPUT_TOUCH_MENU_CLICK,    XRT_INPUT_TOUCH_SYSTEM_CLICK,
	    XRT_INPUT_TOUCH_SQUEEZE_VALUE, XRT_INPUT_TOUCH_TRIGGER_TOUCH, XRT_INPUT_TOUCH_TRIGGER_VALUE,
	    XRT_INPUT_TOUCH_THUMBSTICK_CLICK, XRT_INPUT_TOUCH_THUMBSTICK_TOUCH, XRT_INPUT_TOUCH_THUMBSTICK,
	    XRT_INPUT_TOUCH_THUMBREST_TOUCH, XRT_INPUT_TOUCH_GRIP_POSE, XRT_INPUT_TOUCH_AIM_POSE};
	auto *controller = U_DEVICE_ALLOCATE(QiyuController, U_DEVICE_ALLOC_TRACKING_NONE,
	                                     left ? sizeof(left_inputs) / sizeof(left_inputs[0])
	                                          : sizeof(right_inputs) / sizeof(right_inputs[0]),
	                                     1);
	controller->base.name = XRT_DEVICE_TOUCH_CONTROLLER;
	controller->base.device_type =
	    left ? XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER : XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER;
	controller->base.destroy = controller_destroy;
	controller->base.update_inputs = controller_update_inputs;
	controller->base.set_output = controller_set_output;
	controller->base.get_tracked_pose = controller_get_pose;
	controller->base.tracking_origin = origin;
	controller->left = left;
	for (uint32_t i = 0; i < controller->base.input_count; ++i) {
		controller->base.inputs[i].name = left ? left_inputs[i] : right_inputs[i];
	}
	controller->base.outputs[0].name = XRT_OUTPUT_NAME_TOUCH_HAPTIC;
	std::snprintf(controller->base.str, XRT_DEVICE_NAME_LEN, "Qiyu %s Controller", left ? "Left" : "Right");
	std::snprintf(controller->base.serial, XRT_DEVICE_NAME_LEN, "Qiyu %s", left ? "Left" : "Right");
	{
		std::lock_guard<std::mutex> lock(g_runtime.mutex);
		++g_runtime.device_count;
	}
	return &controller->base;
}
