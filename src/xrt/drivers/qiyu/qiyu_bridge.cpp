// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <mutex>
#include <stdint.h>
#include <string.h>
#include <vector>

#include "QiyuApi.h"

namespace {

struct QiyuApi
{
	void *api_library = nullptr;
	void *core_library = nullptr;
	decltype(&qiyu_Init) init = nullptr;
	decltype(&qiyu_Release) release = nullptr;
	decltype(&qiyu_StartVR) start_vr = nullptr;
	decltype(&qiyu_EndVR) end_vr = nullptr;
	decltype(&qiyu_GetDeviceInfo) get_device_info = nullptr;
	decltype(&qiyu_SetFoveation) set_foveation = nullptr;
	decltype(&qiyu_PredictHeadPose) predict_head_pose = nullptr;
	decltype(&qiyu_GetViewMatrix) get_view_matrix = nullptr;
	decltype(&qiyu_SubmitFrame) submit_frame = nullptr;
	decltype(&qiyu_Update) update = nullptr;
	decltype(&qiyu_IsControllerInit) is_controller_init = nullptr;
	decltype(&qiyu_GetControllerData) get_controller_data = nullptr;
	decltype(&qiyu_StartControllerVibration) start_controller_vibration = nullptr;
	void (*recenter_init)(void *, int) = nullptr;
	void *recenter_instance = nullptr;
	bool recenter_initialized = false;
};

QiyuApi g_api;
jobject g_activity = nullptr;
std::mutex g_sdk_mutex;
bool g_sdk_initialized = false;
bool g_release_pending = false;
bool g_activity_paused = false;
bool g_sdk_release_succeeded = false;
jmethodID g_schedule_release_method = nullptr;
jmethodID g_sdk_released_method = nullptr;

template<typename T>
bool
load_symbol(void *handle, const char *name, T *out_function)
{
	*out_function = reinterpret_cast<T>(dlsym(handle, name));
	if (*out_function == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Missing SDK symbol %s: %s", name, dlerror());
		return false;
	}
	return true;
}

bool
load_qiyu_api()
{
	if (g_api.api_library != nullptr) {
		return true;
	}
	g_api.api_library = dlopen("libqiyuapi.so", RTLD_NOW | RTLD_NOLOAD);
	g_api.core_library = dlopen("libqiyivrsdkcore.so", RTLD_NOW | RTLD_NOLOAD);
	if (g_api.api_library == nullptr || g_api.core_library == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Qiyu SDK libraries were not loaded by Runtime: %s",
		                    dlerror());
		return false;
	}
	const bool loaded =
	       load_symbol(g_api.api_library, "qiyu_Init", &g_api.init) &&
	       load_symbol(g_api.api_library, "qiyu_Release", &g_api.release) &&
	       load_symbol(g_api.api_library, "qiyu_StartVR", &g_api.start_vr) &&
	       load_symbol(g_api.api_library, "qiyu_EndVR", &g_api.end_vr) &&
	       load_symbol(g_api.api_library, "qiyu_GetDeviceInfo", &g_api.get_device_info) &&
	       load_symbol(g_api.api_library, "qiyu_PredictHeadPose", &g_api.predict_head_pose) &&
	       load_symbol(g_api.api_library, "qiyu_GetViewMatrix", &g_api.get_view_matrix) &&
	       load_symbol(g_api.api_library, "qiyu_SubmitFrame", &g_api.submit_frame) &&
	       load_symbol(g_api.api_library, "qiyu_Update", &g_api.update) &&
	       load_symbol(g_api.api_library, "qiyu_IsControllerInit", &g_api.is_controller_init) &&
	       load_symbol(g_api.api_library, "qiyu_GetControllerData", &g_api.get_controller_data) &&
	       load_symbol(g_api.api_library, "qiyu_StartControllerVibration", &g_api.start_controller_vibration);
	if (loaded) {
		g_api.set_foveation = reinterpret_cast<decltype(g_api.set_foveation)>(
		    dlsym(g_api.api_library, "qiyu_SetFoveation"));
		if (g_api.set_foveation == nullptr) {
			__android_log_print(ANDROID_LOG_WARN, "QiyuBridge",
			                    "Qiyu SDK foveation control is unavailable");
		}

		g_api.recenter_init = reinterpret_cast<decltype(g_api.recenter_init)>(
		    dlsym(g_api.core_library, "_ZN10QiyiVRCore12QiyuRecenter4initEi"));
		g_api.recenter_instance = dlsym(
		    g_api.core_library,
		    "_ZZN10QiyiVRCore9SingletonINS_12QiyuRecenterEE8InstanceEvE8instance");
		if (g_api.recenter_init == nullptr || g_api.recenter_instance == nullptr) {
			__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
			                    "Qiyu SDK recenter UI entry points are unavailable");
		}
	}
	return loaded;
}

void
update_qiyu_sdk(float delta_time)
{
	if (!g_api.recenter_initialized && g_api.recenter_init != nullptr &&
	    g_api.recenter_instance != nullptr) {
		// QiyuRecenter uses 1 for GLES, unlike qiyu_GraphicsApi.
		g_api.recenter_init(g_api.recenter_instance, 1);
		g_api.recenter_initialized = true;
		__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "Initialized Qiyu SDK recenter UI");
	}
	g_api.update(delta_time);
}

bool
release_qiyu_sdk(JNIEnv *env, jclass bootstrap)
{
	if (!g_sdk_initialized) {
		g_release_pending = false;
		return true;
	}
	if (g_api.release == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Qiyu SDK release function is unavailable");
		return false;
	}

	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_Release enter");
	const bool released = g_api.release();
	if (!released) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "qiyu_Release failed");
		return false;
	}
	if (g_activity != nullptr) {
		env->DeleteGlobalRef(g_activity);
		g_activity = nullptr;
	}
	g_sdk_initialized = false;
	g_release_pending = false;
	g_activity_paused = false;
	g_sdk_release_succeeded = true;
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_Release return: true");
	env->CallStaticVoidMethod(bootstrap, g_sdk_released_method);
	if (env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not notify Java of Qiyu SDK release");
		env->ExceptionClear();
	}
	return true;
}

bool
register_qiyu_plugin_natives(JNIEnv *env)
{
	if (g_api.core_library == nullptr) {
		return false;
	}

	JNINativeMethod methods[] = {
	    {const_cast<char *>("sxrRecenter"),
	     const_cast<char *>("()V"),
	     dlsym(g_api.core_library, "Java_com_qiyi_qiyivrsdkcore_AndroidPlugin_sxrRecenter")},
	    {const_cast<char *>("updateBoundaryPoints"),
	     const_cast<char *>("([F)V"),
	     dlsym(g_api.core_library, "Java_com_qiyi_qiyivrsdkcore_AndroidPlugin_updateBoundaryPoints")},
	    {const_cast<char *>("onBoundaryChanged"),
	     const_cast<char *>("(I)V"),
	     dlsym(g_api.core_library, "Java_com_qiyi_qiyivrsdkcore_AndroidPlugin_onBoundaryChanged")},
	    {const_cast<char *>("onIPDChanged"),
	     const_cast<char *>("(I)V"),
	     dlsym(g_api.core_library, "Java_com_qiyi_qiyivrsdkcore_AndroidPlugin_onIPDChanged")},
	    {const_cast<char *>("setNativeAssetManager"),
	     const_cast<char *>("(Landroid/content/res/AssetManager;)V"),
	     dlsym(g_api.core_library, "Java_com_qiyi_qiyivrsdkcore_AndroidPlugin_setNativeAssetManager")},
	};
	for (const JNINativeMethod &method : methods) {
		if (method.fnPtr == nullptr) {
			__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Missing AndroidPlugin native method %s",
			                    method.name);
			return false;
		}
	}

	jclass plugin_class = env->FindClass("com/qiyi/qiyivrsdkcore/AndroidPlugin");
	if (plugin_class == nullptr || env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not load AndroidPlugin from Runtime loader");
		env->ExceptionClear();
		return false;
	}
	const jint result = env->RegisterNatives(plugin_class, methods, sizeof(methods) / sizeof(methods[0]));
	env->DeleteLocalRef(plugin_class);
	if (result != JNI_OK || env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not register AndroidPlugin native methods");
		env->ExceptionClear();
		return false;
	}
	return true;
}

jboolean
native_initialize(JNIEnv *env, jclass bootstrap, jobject activity)
{
	JavaVM *vm = nullptr;
	if (activity == nullptr || env->GetJavaVM(&vm) != JNI_OK || vm == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Invalid arguments to initialize Qiyu SDK");
		return JNI_FALSE;
	}
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (g_sdk_initialized) {
		if (g_activity != nullptr && env->IsSameObject(g_activity, activity)) {
			g_release_pending = false;
			g_activity_paused = false;
			__android_log_print(ANDROID_LOG_INFO, "QiyuBridge",
			                    "Reusing process-scoped Qiyu SDK initialization");
			return JNI_TRUE;
		}
		if (!release_qiyu_sdk(env, bootstrap)) {
			return JNI_FALSE;
		}
	}
	if (!load_qiyu_api()) {
		return JNI_FALSE;
	}
	if (!register_qiyu_plugin_natives(env)) {
		return JNI_FALSE;
	}
	jobject activity_global = env->NewGlobalRef(activity);
	if (activity_global == nullptr || env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not retain the Activity for Qiyu SDK");
		return JNI_FALSE;
	}
	if (!g_api.init(activity_global, vm, qiyu_GraphicsApi::GA_OpenGLES, qiyu_TrackingOriginMode::TM_Ground, false)) {
		env->DeleteGlobalRef(activity_global);
		return JNI_FALSE;
	}
	g_activity = activity_global;
	g_sdk_initialized = true;
	g_sdk_release_succeeded = false;
	g_activity_paused = false;
	return JNI_TRUE;
}

jboolean
native_get_device_info(JNIEnv *env, jclass, jintArray dimensions, jfloatArray frusta)
{
	if (dimensions == nullptr || frusta == nullptr || env->GetArrayLength(dimensions) < 2 ||
	    env->GetArrayLength(frusta) < 10) {
		return JNI_FALSE;
	}
	const qiyu_DeviceInfo info = g_api.get_device_info();
	const jint dims[] = {info.iEyeTargetWidth, info.iEyeTargetHeight};
	const jfloat values[] = {info.frustumLeftEye.left,  info.frustumLeftEye.right, info.frustumLeftEye.top,
	                         info.frustumLeftEye.bottom, info.frustumLeftEye.near,  info.frustumRightEye.left,
	                         info.frustumRightEye.right, info.frustumRightEye.top, info.frustumRightEye.bottom,
	                         info.frustumRightEye.near};
	env->SetIntArrayRegion(dimensions, 0, 2, dims);
	env->SetFloatArrayRegion(frusta, 0, 10, values);
	return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

jboolean
native_predict_head_pose(JNIEnv *env, jclass, jfloat prediction_ms, jfloatArray pose, jlongArray metadata)
{
	if (pose == nullptr || metadata == nullptr || env->GetArrayLength(pose) < 7 ||
	    env->GetArrayLength(metadata) < 4) {
		return JNI_FALSE;
	}
	const qiyu_HeadPoseState state = g_api.predict_head_pose(prediction_ms);
	const jfloat pose_values[] = {state.pose.position.x, state.pose.position.y, state.pose.position.z,
	                              state.pose.rotation.x, state.pose.rotation.y, state.pose.rotation.z,
	                              state.pose.rotation.w};
	const jlong metadata_values[] = {state.poseStatus, static_cast<jlong>(state.poseTimeStampNs),
	                                 static_cast<jlong>(state.poseFetchTimeNs),
	                                 static_cast<jlong>(state.expectedDisplayTimeNs)};
	env->SetFloatArrayRegion(pose, 0, 7, pose_values);
	env->SetLongArrayRegion(metadata, 0, 4, metadata_values);
	return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

jboolean
native_get_controller_data(JNIEnv *env, jclass, jfloatArray values, jintArray states)
{
	if (values == nullptr || states == nullptr || env->GetArrayLength(values) < 34 ||
	    env->GetArrayLength(states) < 6) {
		return JNI_FALSE;
	}

	qiyu_ControllerData controllers[2]{};
	if (g_api.is_controller_init()) {
		g_api.get_controller_data(&controllers[0], &controllers[1]);
	}

	jfloat pose_values[34]{};
	jint state_values[6]{};
	for (int i = 0; i < 2; ++i) {
		const qiyu_ControllerData &controller = controllers[i];
		state_values[i * 3] = controller.isConnect;
		state_values[i * 3 + 1] = controller.button;
		state_values[i * 3 + 2] = controller.buttonTouch;
		const int offset = i * 17;
		const jfloat controller_values[] = {
		    controller.triggerForce, controller.gripForce, controller.joyStickPos.x, controller.joyStickPos.y,
		    controller.position.x,  controller.position.y, controller.position.z,   controller.rotation.x,
		    controller.rotation.y,  controller.rotation.z, controller.rotation.w,   controller.velocity.x,
		    controller.velocity.y, controller.velocity.z, controller.angVelocity.x,
		    controller.angVelocity.y, controller.angVelocity.z};
		for (int j = 0; j < 17; ++j) {
			pose_values[offset + j] = controller_values[j];
		}
	}
	env->SetFloatArrayRegion(values, 0, 34, pose_values);
	env->SetIntArrayRegion(states, 0, 6, state_values);
	return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

jboolean
native_start_controller_vibration(JNIEnv *, jclass, jint controller_mask, jfloat amplitude, jfloat duration)
{
	if (g_api.start_controller_vibration == nullptr || !std::isfinite(amplitude) || !std::isfinite(duration) ||
	    amplitude < 0.0f || amplitude > 1.0f || duration < 0.0f || duration > 4.0f) {
		return JNI_FALSE;
	}
	const auto mask = static_cast<qiyu_ControllerMask>(controller_mask);
	if (mask != qiyu_ControllerMask::CM_Left && mask != qiyu_ControllerMask::CM_Right) {
		return JNI_FALSE;
	}
	g_api.start_controller_vibration(mask, amplitude, duration);
	return JNI_TRUE;
}

jboolean
native_start_vr(JNIEnv *env, jclass, jlong window, jfloatArray tracking_offset)
{
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_StartVR enter: window_valid=%d", window != 0);
	if (window == 0 || tracking_offset == nullptr || env->GetArrayLength(tracking_offset) < 1) {
		__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_StartVR return: false");
		return JNI_FALSE;
	}
	if (!g_api.start_vr(reinterpret_cast<ANativeWindow *>(window), PL_Maximum, PL_Maximum)) {
		__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_StartVR return: false");
		return JNI_FALSE;
	}

	const qiyu_HeadPoseState pose_state = g_api.predict_head_pose(0.0f);
	qiyu_Matrix4 left_view{};
	qiyu_Matrix4 right_view{};
	const qiyu_Quaternion identity_rotation{0.0f, 0.0f, 0.0f, 1.0f};
	float qiyu_tracking_offset = 0.0f;
	if (!g_api.get_view_matrix(left_view, right_view, qiyu_tracking_offset, pose_state, identity_rotation,
	                           identity_rotation) ||
	    !std::isfinite(qiyu_tracking_offset)) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
		                    "qiyu_GetViewMatrix failed or returned invalid tracking offset: %.4f",
		                    qiyu_tracking_offset);
		g_api.end_vr();
		__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_StartVR return: false");
		return JNI_FALSE;
	}

	const float xr_tracking_offset = -qiyu_tracking_offset;
	env->SetFloatArrayRegion(tracking_offset, 0, 1, &xr_tracking_offset);
	if (env->ExceptionCheck()) {
		g_api.end_vr();
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not return the Qiyu tracking offset to Monado");
		return JNI_FALSE;
	}
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge",
	                    "qiyu_GetViewMatrix tracking offset: qiyu=%.4f m xr=%.4f m", qiyu_tracking_offset,
	                    xr_tracking_offset);
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_StartVR return: true");
	return JNI_TRUE;
}

jboolean
native_submit_frame(JNIEnv *env,
                    jclass,
                    jint left_texture,
                    jint right_texture,
                    jfloatArray pose,
                    jlongArray metadata,
                    jfloat delta_time)
{
	if (pose == nullptr || metadata == nullptr || env->GetArrayLength(pose) < 7 ||
	    env->GetArrayLength(metadata) < 4 || left_texture <= 0 || right_texture <= 0) {
		return JNI_FALSE;
	}

	jfloat pose_values[7]{};
	jlong metadata_values[4]{};
	env->GetFloatArrayRegion(pose, 0, 7, pose_values);
	env->GetLongArrayRegion(metadata, 0, 4, metadata_values);
	if (env->ExceptionCheck()) {
		return JNI_FALSE;
	}

	qiyu_FrameParam frame{};
	frame.minVsyncs = 1;
	frame.headPoseState.pose.position = {pose_values[0], pose_values[1], pose_values[2]};
	frame.headPoseState.pose.rotation = {pose_values[3], pose_values[4], pose_values[5], pose_values[6]};
	frame.headPoseState.poseStatus = static_cast<int32_t>(metadata_values[0]);
	frame.headPoseState.poseTimeStampNs = static_cast<uint64_t>(metadata_values[1]);
	frame.headPoseState.poseFetchTimeNs = static_cast<uint64_t>(metadata_values[2]);
	frame.headPoseState.expectedDisplayTimeNs = static_cast<uint64_t>(metadata_values[3]);

	const float lower_left_positions[] = {-1.0f, -1.0f, 0.0f, 1.0f};
	const float lower_right_positions[] = {1.0f, -1.0f, 0.0f, 1.0f};
	const float upper_left_positions[] = {-1.0f, 1.0f, 0.0f, 1.0f};
	const float upper_right_positions[] = {1.0f, 1.0f, 0.0f, 1.0f};
	const float lower_uvs[] = {0.0f, 0.0f, 1.0f, 0.0f};
	const float upper_uvs[] = {0.0f, 1.0f, 1.0f, 1.0f};
	const float identity[] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
	                          0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
	const jint textures[] = {left_texture, right_texture};
	const qiyu_RenderLayer_EyeMask eyes[] = {RL_EyeMask_Left, RL_EyeMask_Right};
	for (int i = 0; i < 2; ++i) {
		qiyu_RenderLayer &layer = frame.renderLayers[i];
		layer.imageHandle = textures[i];
		layer.imageType = TT_Texture;
		layer.eyeMask = eyes[i];
		memcpy(layer.imageCoords.LowerLeftPos, lower_left_positions, sizeof(lower_left_positions));
		memcpy(layer.imageCoords.LowerRightPos, lower_right_positions, sizeof(lower_right_positions));
		memcpy(layer.imageCoords.UpperLeftPos, upper_left_positions, sizeof(upper_left_positions));
		memcpy(layer.imageCoords.UpperRightPos, upper_right_positions, sizeof(upper_right_positions));
		memcpy(layer.imageCoords.LowerUVs, lower_uvs, sizeof(lower_uvs));
		memcpy(layer.imageCoords.UpperUVs, upper_uvs, sizeof(upper_uvs));
		memcpy(layer.imageCoords.TransformMatrix, identity, sizeof(identity));
	}

	using Clock = std::chrono::steady_clock;
	static Clock::time_point timing_window_start = Clock::now();
	static uint64_t update_total_ns = 0;
	static uint64_t submit_total_ns = 0;
	static uint64_t update_max_ns = 0;
	static uint64_t submit_max_ns = 0;
	static uint32_t timing_frame_count = 0;

	const auto update_start = Clock::now();
	update_qiyu_sdk(delta_time);
	const uint64_t update_ns =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - update_start).count());
	const auto submit_start = Clock::now();
	const bool submitted = g_api.submit_frame(frame);
	const uint64_t submit_ns =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - submit_start).count());
	update_total_ns += update_ns;
	submit_total_ns += submit_ns;
	update_max_ns = std::max(update_max_ns, update_ns);
	submit_max_ns = std::max(submit_max_ns, submit_ns);
	++timing_frame_count;
	if (Clock::now() - timing_window_start >= std::chrono::seconds(1)) {
		const double frame_count = static_cast<double>(timing_frame_count);
		__android_log_print(ANDROID_LOG_WARN, "QiyuBridge",
		                    "Qiyu API timing: frames=%u update_avg/max_ms=%.2f/%.2f submit_avg/max_ms=%.2f/%.2f",
		                    timing_frame_count, update_total_ns / frame_count / 1000000.0,
		                    update_max_ns / 1000000.0, submit_total_ns / frame_count / 1000000.0,
		                    submit_max_ns / 1000000.0);
		timing_window_start = Clock::now();
		update_total_ns = 0;
		submit_total_ns = 0;
		update_max_ns = 0;
		submit_max_ns = 0;
		timing_frame_count = 0;
	}
	if (!submitted) {
		static bool logged_failure = false;
		if (!logged_failure) {
			__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
			                    "qiyu_SubmitFrame rejected the frame: textures=%d/%d poseStatus=%d",
			                    left_texture, right_texture, frame.headPoseState.poseStatus);
			logged_failure = true;
		}
	}
	return submitted ? JNI_TRUE : JNI_FALSE;
}

jboolean
native_end_vr(JNIEnv *, jclass)
{
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_EndVR enter");
	const bool ended = g_api.end_vr();
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "qiyu_EndVR return: %s", ended ? "true" : "false");
	return ended ? JNI_TRUE : JNI_FALSE;
}

jboolean
native_submit_direct_frame(
    JNIEnv *env, jclass, jint texture, jfloatArray pose, jlongArray metadata, jfloat delta_time, jboolean flip_y)
{
	if (texture <= 0 || pose == nullptr || metadata == nullptr || env->GetArrayLength(pose) < 7 ||
	    env->GetArrayLength(metadata) < 4 || g_api.submit_frame == nullptr || g_api.update == nullptr) {
		return JNI_FALSE;
	}

	jfloat pose_values[7]{};
	jlong metadata_values[4]{};
	env->GetFloatArrayRegion(pose, 0, 7, pose_values);
	env->GetLongArrayRegion(metadata, 0, 4, metadata_values);
	if (env->ExceptionCheck()) {
		return JNI_FALSE;
	}

	qiyu_FrameParam frame{};
	frame.minVsyncs = 1;
	frame.headPoseState.pose.position = {pose_values[0], pose_values[1], pose_values[2]};
	frame.headPoseState.pose.rotation = {pose_values[3], pose_values[4], pose_values[5], pose_values[6]};
	frame.headPoseState.poseStatus = static_cast<int32_t>(metadata_values[0]);
	frame.headPoseState.poseTimeStampNs = static_cast<uint64_t>(metadata_values[1]);
	frame.headPoseState.poseFetchTimeNs = static_cast<uint64_t>(metadata_values[2]);
	frame.headPoseState.expectedDisplayTimeNs = static_cast<uint64_t>(metadata_values[3]);

	const float lower_left_positions[] = {-1.0f, -1.0f, 0.0f, 1.0f};
	const float lower_right_positions[] = {1.0f, -1.0f, 0.0f, 1.0f};
	const float upper_left_positions[] = {-1.0f, 1.0f, 0.0f, 1.0f};
	const float upper_right_positions[] = {1.0f, 1.0f, 0.0f, 1.0f};
	const float lower_uvs[] = {0.0f, flip_y == JNI_TRUE ? 1.0f : 0.0f, 1.0f, flip_y == JNI_TRUE ? 1.0f : 0.0f};
	const float upper_uvs[] = {0.0f, flip_y == JNI_TRUE ? 0.0f : 1.0f, 1.0f, flip_y == JNI_TRUE ? 0.0f : 1.0f};
	const float identity[] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
	                          0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
	const qiyu_RenderLayer_EyeMask eyes[] = {RL_EyeMask_Left, RL_EyeMask_Right};
	for (int i = 0; i < 2; ++i) {
		qiyu_RenderLayer &layer = frame.renderLayers[i];
		layer.imageHandle = texture;
		layer.imageType = TT_TextureArray;
		layer.eyeMask = eyes[i];
		memcpy(layer.imageCoords.LowerLeftPos, lower_left_positions, sizeof(lower_left_positions));
		memcpy(layer.imageCoords.LowerRightPos, lower_right_positions, sizeof(lower_right_positions));
		memcpy(layer.imageCoords.UpperLeftPos, upper_left_positions, sizeof(upper_left_positions));
		memcpy(layer.imageCoords.UpperRightPos, upper_right_positions, sizeof(upper_right_positions));
		memcpy(layer.imageCoords.LowerUVs, lower_uvs, sizeof(lower_uvs));
		memcpy(layer.imageCoords.UpperUVs, upper_uvs, sizeof(upper_uvs));
		memcpy(layer.imageCoords.TransformMatrix, identity, sizeof(identity));
	}

	update_qiyu_sdk(delta_time);
	return g_api.submit_frame(frame) ? JNI_TRUE : JNI_FALSE;
}

jboolean
native_release_if_pending(JNIEnv *env, jclass bootstrap)
{
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (g_release_pending && !release_qiyu_sdk(env, bootstrap)) {
		return JNI_FALSE;
	}
	return g_sdk_release_succeeded ? JNI_TRUE : JNI_FALSE;
}

jboolean
native_activity_paused(JNIEnv *env, jclass bootstrap, jobject activity)
{
	if (activity == nullptr) {
		return JNI_FALSE;
	}
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (!g_sdk_initialized || g_activity == nullptr || !env->IsSameObject(g_activity, activity)) {
		return JNI_TRUE;
	}
	g_activity_paused = true;
	if (g_release_pending) {
		return release_qiyu_sdk(env, bootstrap) ? JNI_TRUE : JNI_FALSE;
	}
	return JNI_TRUE;
}

jboolean
native_activity_resumed(JNIEnv *env, jclass, jobject activity)
{
	if (activity == nullptr) {
		return JNI_FALSE;
	}
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (!g_sdk_initialized || g_activity == nullptr || !env->IsSameObject(g_activity, activity)) {
		return JNI_TRUE;
	}
	g_release_pending = false;
	g_activity_paused = false;
	return JNI_TRUE;
}

jboolean
native_activity_destroyed(JNIEnv *env, jclass bootstrap, jobject activity)
{
	if (activity == nullptr) {
		return JNI_FALSE;
	}
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (!g_sdk_initialized) {
		return g_sdk_release_succeeded ? JNI_TRUE : JNI_FALSE;
	}
	if (g_activity == nullptr || !env->IsSameObject(g_activity, activity)) {
		return JNI_FALSE;
	}
	g_activity_paused = true;
	if (g_release_pending) {
		if (!release_qiyu_sdk(env, bootstrap)) {
			return JNI_FALSE;
		}
	}
	return g_sdk_release_succeeded ? JNI_TRUE : JNI_FALSE;
}

jboolean
native_release(JNIEnv *env, jclass clazz)
{
	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (!g_sdk_initialized) {
		return JNI_TRUE;
	}
	g_release_pending = true;
	if (g_activity_paused) {
		return release_qiyu_sdk(env, clazz) ? JNI_TRUE : JNI_FALSE;
	}
	if (g_schedule_release_method == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Qiyu SDK release scheduler is unavailable");
		return release_qiyu_sdk(env, clazz) ? JNI_TRUE : JNI_FALSE;
	}
	const jboolean scheduled = env->CallStaticBooleanMethod(clazz, g_schedule_release_method);
	if (env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not schedule Qiyu SDK release");
		env->ExceptionClear();
		return release_qiyu_sdk(env, clazz) ? JNI_TRUE : JNI_FALSE;
	}
	if (scheduled != JNI_TRUE) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Qiyu SDK release scheduling failed");
		return release_qiyu_sdk(env, clazz) ? JNI_TRUE : JNI_FALSE;
	}
	__android_log_print(ANDROID_LOG_INFO, "QiyuBridge", "Scheduled Qiyu SDK release after 500 ms");
	return JNI_TRUE;
}

jboolean
native_set_foveation_level(JNIEnv *, jclass, jint level)
{
	qiyu_FoveationLevel qiyu_level;
	switch (level) {
	case 0: qiyu_level = FL_None; break;
	case 1: qiyu_level = FL_Low; break;
	case 2: qiyu_level = FL_Medium; break;
	case 3: qiyu_level = FL_High; break;
	default:
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Invalid foveation level: %d", level);
		return JNI_FALSE;
	}

	std::lock_guard<std::mutex> lock(g_sdk_mutex);
	if (!g_sdk_initialized) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
		                    "Cannot set foveation level %d: Qiyu SDK is not initialized", level);
		return JNI_FALSE;
	}
	if (g_release_pending) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
		                    "Cannot set foveation level %d: Qiyu SDK release is pending", level);
		return JNI_FALSE;
	}
	if (g_api.set_foveation == nullptr) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge",
		                    "Cannot set foveation level %d: SDK symbol qiyu_SetFoveation is unavailable", level);
		return JNI_FALSE;
	}

	const bool set = g_api.set_foveation(qiyu_level, nullptr);
	__android_log_print(set ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "QiyuBridge",
	                    "qiyu_SetFoveation level=%d result=%d", level, set);
	return set ? JNI_TRUE : JNI_FALSE;
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
JNI_OnLoad(JavaVM *vm, void *)
{
	JNIEnv *env = nullptr;
	if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK || env == nullptr) {
		return JNI_ERR;
	}
	jclass bootstrap = env->FindClass("org/freedesktop/monado/openxr_runtime/QiyuRuntimeBootstrap");
	if (bootstrap == nullptr || env->ExceptionCheck()) {
		env->ExceptionClear();
		return JNI_ERR;
	}
	g_schedule_release_method = env->GetStaticMethodID(bootstrap, "scheduleQiyuSdkRelease", "()Z");
	if (g_schedule_release_method == nullptr || env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not find Qiyu SDK release scheduler");
		env->ExceptionClear();
		env->DeleteLocalRef(bootstrap);
		return JNI_ERR;
	}
	g_sdk_released_method = env->GetStaticMethodID(bootstrap, "onQiyuSdkReleased", "()V");
	if (g_sdk_released_method == nullptr || env->ExceptionCheck()) {
		__android_log_print(ANDROID_LOG_ERROR, "QiyuBridge", "Could not find Qiyu SDK release callback");
		env->ExceptionClear();
		env->DeleteLocalRef(bootstrap);
		return JNI_ERR;
	}

	JNINativeMethod methods[] = {
	    {const_cast<char *>("nativeInitializeQiyuSdk"), const_cast<char *>("(Landroid/app/Activity;)Z"),
	     reinterpret_cast<void *>(native_initialize)},
	    {const_cast<char *>("nativeGetDeviceInfo"), const_cast<char *>("([I[F)Z"),
	     reinterpret_cast<void *>(native_get_device_info)},
	    {const_cast<char *>("nativePredictHeadPose"), const_cast<char *>("(F[F[J)Z"),
	     reinterpret_cast<void *>(native_predict_head_pose)},
	    {const_cast<char *>("nativeGetControllerData"), const_cast<char *>("([F[I)Z"),
	     reinterpret_cast<void *>(native_get_controller_data)},
	    {const_cast<char *>("nativeStartControllerVibration"), const_cast<char *>("(IFF)Z"),
	     reinterpret_cast<void *>(native_start_controller_vibration)},
	    {const_cast<char *>("nativeStartVR"), const_cast<char *>("(J[F)Z"),
	     reinterpret_cast<void *>(native_start_vr)},
	    {const_cast<char *>("nativeSubmitFrame"), const_cast<char *>("(II[F[JF)Z"),
	     reinterpret_cast<void *>(native_submit_frame)},
	    {const_cast<char *>("nativeSubmitDirectFrame"), const_cast<char *>("(I[F[JFZ)Z"),
	     reinterpret_cast<void *>(native_submit_direct_frame)},
	    {const_cast<char *>("nativeEndVR"), const_cast<char *>("()Z"), reinterpret_cast<void *>(native_end_vr)},
	    {const_cast<char *>("nativeRelease"), const_cast<char *>("()Z"), reinterpret_cast<void *>(native_release)},
	    {const_cast<char *>("nativeReleaseIfPending"), const_cast<char *>("()Z"),
	     reinterpret_cast<void *>(native_release_if_pending)},
	    {const_cast<char *>("nativeSetFoveationLevel"), const_cast<char *>("(I)Z"),
	     reinterpret_cast<void *>(native_set_foveation_level)},
	    {const_cast<char *>("nativeActivityPaused"), const_cast<char *>("(Landroid/app/Activity;)Z"),
	     reinterpret_cast<void *>(native_activity_paused)},
	    {const_cast<char *>("nativeActivityResumed"), const_cast<char *>("(Landroid/app/Activity;)Z"),
	     reinterpret_cast<void *>(native_activity_resumed)},
	    {const_cast<char *>("nativeActivityDestroyed"), const_cast<char *>("(Landroid/app/Activity;)Z"),
	     reinterpret_cast<void *>(native_activity_destroyed)},
	};
	const jint result = env->RegisterNatives(bootstrap, methods, sizeof(methods) / sizeof(methods[0]));
	env->DeleteLocalRef(bootstrap);
	if (result != JNI_OK || env->ExceptionCheck()) {
		env->ExceptionClear();
		return JNI_ERR;
	}
	return JNI_VERSION_1_6;
}
