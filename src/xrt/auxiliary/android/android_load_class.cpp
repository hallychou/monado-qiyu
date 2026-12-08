// Copyright 2020, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Implementations for loading Java code from a package.
 * @author Rylie Pavlik <rylie.pavlik@collabora.com>
 * @ingroup aux_android
 */

#include "android_load_class.hpp"
#include "android_load_class.h"

#include "util/u_logging.h"

#include "wrap/android.content.h"
#include "wrap/android.content.pm.h"
#include "wrap/dalvik.system.h"

#include "jni.h"

#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unistd.h>

using wrap::android::content::Context;
using wrap::android::content::pm::ApplicationInfo;
using wrap::android::content::pm::PackageManager;
using wrap::dalvik::system::DexClassLoader;

namespace {

jclass
get_cached_runtime_class(JavaVM *vm, jobject application_context, const char *class_name)
{
	if (vm == nullptr || application_context == nullptr || class_name == nullptr) {
		U_LOG_E("Invalid arguments for loading runtime Java class");
		return nullptr;
	}

	jni::init(vm);
	static std::mutex cache_mutex;
	static std::unordered_map<std::string, jclass> cache;
	std::lock_guard<std::mutex> lock(cache_mutex);
	auto it = cache.find(class_name);
	if (it != cache.end()) {
		return it->second;
	}

	auto clazz = xrt::auxiliary::android::loadClassFromRuntimeApk(application_context, class_name);
	if (clazz.isNull()) {
		return nullptr;
	}
	JNIEnv *env = jni::env();
	if (env == nullptr) {
		U_LOG_E("Could not access Java environment while loading runtime class %s", class_name);
		return nullptr;
	}
	jclass global_class = static_cast<jclass>(env->NewGlobalRef(clazz.object().getHandle()));
	if (global_class == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not retain runtime Java class %s", class_name);
		return nullptr;
	}
	cache.emplace(class_name, global_class);
	return global_class;
}

} // namespace

namespace xrt::auxiliary::android {

static constexpr char kIntentAction[] = "org.khronos.openxr.OpenXRRuntimeService";

/*!
 * Hacky way to retrieve runtime source dir.
 */
static std::string
getRuntimeSourceDir()
{
	Dl_info info{};
	std::string dir;
	if (dladdr((void *)&getRuntimeSourceDir, &info)) {
		// dli_filename is full path of the library contains the symbol. For example:
		// /data/app/~~sha27MVNR46wLF-96zA_LQ==/org.freedesktop.monado.openxr_runtime.out_of_process-cqs8L2Co3WfHGgvDwF12JA==/lib/arm64/libopenxr_monado.so
		dir = info.dli_fname;

		// Trim trailing lib path to .so (e.g. /lib/arm64/libopenxr_monado.so)
		dir = dir.substr(0, dir.find("/lib/"));

		// In case the SO is not extracted, trim off the base APK name and !
		// This finishes handling cases like:
		// /data/app/~~sha27MVNR46wLF-96zA_LQ==/org.freedesktop.monado.openxr_runtime.out_of_process-cqs8L2Co3WfHGgvDwF12JA==/base.apk!/lib/arm64/libopenxr_monado.so
		dir = dir.substr(0, dir.find("/base.apk!"));
	}

	return dir;
}

static std::string
getRuntimeNativeLibraryDir()
{
	Dl_info info{};
	if (!dladdr((void *)&getRuntimeSourceDir, &info)) {
		return {};
	}

	std::string path = info.dli_fname;
	const size_t separator = path.find_last_of('/');
	if (separator == std::string::npos) {
		return {};
	}
	return path.substr(0, separator);
}

static bool
runtimeLibraryIsLoaderNamed()
{
	Dl_info info{};
	if (!dladdr((void *)&getRuntimeSourceDir, &info)) {
		return false;
	}

	const std::string path = info.dli_fname;
	const size_t separator = path.find_last_of('/');
	return path.substr(separator == std::string::npos ? 0 : separator + 1) == "libopenxr_loader.so";
}

ApplicationInfo
getAppInfo(std::string const &packageName, jobject application_context)
{
	try {
		auto context = Context{application_context};
		if (context.isNull()) {
			U_LOG_E("getAppInfo: application_context was null");
			return {};
		}
		auto packageManager = PackageManager{context.getPackageManager()};
		if (packageManager.isNull()) {
			U_LOG_E(
			    "getAppInfo: "
			    "application_context.getPackageManager() returned null");
			return {};
		}
		auto intent = wrap::android::content::Intent::construct(kIntentAction);
		auto resolutions = packageManager.queryIntentServices(
		    intent, PackageManager::GET_META_DATA | PackageManager::GET_SHARED_LIBRARY_FILES);
		if (resolutions.isNull() || resolutions.size() == 0) {
			U_LOG_E(
			    "getAppInfo: "
			    "application_context.getPackageManager().queryIntentServices() returned null or empty");
			return {};
		}
		const auto n = resolutions.size();
		ApplicationInfo appInfo;
		for (int32_t i = 0; i < n; ++i) {
			wrap::android::content::pm::ResolveInfo resolution{resolutions.get(i)};
			auto service = resolution.getServiceInfo();
			if (service.isNull()) {
				continue;
			}
			U_LOG_I("getAppInfo: Considering package %s", service.getPackageName().c_str());
			if (service.getPackageName() == packageName) {
				appInfo = service.getApplicationInfo();
				break;
			}
		}

		if (appInfo.isNull()) {
			U_LOG_E(
			    "getAppInfo: "
			    "could not find a package advertising the intent %s named %s",
			    kIntentAction, packageName.c_str());
			return {};
		}
		return appInfo;
	} catch (std::exception const &e) {
		U_LOG_E("Could not get App Info: %s", e.what());
		return {};
	}
}

wrap::java::lang::Class
loadClassFromPackage(ApplicationInfo applicationInfo, jobject application_context, const char *clazz_name)
{
	auto context = Context{application_context}.getApplicationContext();
	auto pkgContext = context.createPackageContext(
	    applicationInfo.getPackageName(), Context::CONTEXT_IGNORE_SECURITY | Context::CONTEXT_INCLUDE_CODE);

	// Not using ClassLoader.loadClass because it expects a /-delimited
	// class name, while we have a .-delimited class name.
	// This does work
	wrap::java::lang::ClassLoader pkgClassLoader = pkgContext.getClassLoader();

	try {
		auto loadedClass = pkgClassLoader.loadClass(std::string(clazz_name));
		if (loadedClass.isNull()) {
			U_LOG_E("Could not load class for name %s", clazz_name);
			return wrap::java::lang::Class();
		}

		return loadedClass;
	} catch (std::exception const &e) {
		U_LOG_E("Could not load class '%s' forName: %s", clazz_name, e.what());
		return wrap::java::lang::Class();
	}
}

static wrap::java::lang::Class
loadClassFromApkWithNativePath(jobject application_context,
                               const char *apk_path,
                               const char *clazz_name,
                               const std::string &native_search_path)
{
	Context context = Context{application_context}.getApplicationContext();
	DexClassLoader classLoader =
	    DexClassLoader::construct(apk_path, native_search_path, context.getClassLoader().object());
	try {
		auto loadedClass = classLoader.loadClass(std::string(clazz_name));
		if (loadedClass.isNull()) {
			U_LOG_E("Could not load class for name %s from %s", clazz_name, apk_path);
			return wrap::java::lang::Class();
		}

		return loadedClass;
	} catch (std::exception const &e) {
		U_LOG_E("Could not load class '%s' from '%s' forName: %s", clazz_name, apk_path, e.what());
		return wrap::java::lang::Class();
	}
}

wrap::java::lang::Class
loadClassFromApk(jobject application_context, const char *apk_path, const char *clazz_name)
{
	return loadClassFromApkWithNativePath(application_context, apk_path, clazz_name, "");
}

static ApplicationInfo
getRuntimeAppInfoForClass(jobject application_context, const char *clazz_name)
{
	// When repackaged as libopenxr_loader.so, dladdr points at the client APK instead.
	const bool needs_qiyu_sdk =
	    strcmp(clazz_name, "org.freedesktop.monado.openxr_runtime.QiyuRuntimeBootstrap") == 0;
	try {
		auto context = Context{application_context};
		if (context.isNull()) {
			U_LOG_E("Could not find runtime package for %s: application context is null", clazz_name);
			return {};
		}
		auto package_manager = PackageManager{context.getPackageManager()};
		if (package_manager.isNull()) {
			U_LOG_E("Could not find runtime package for %s: package manager is null", clazz_name);
			return {};
		}
		auto intent = wrap::android::content::Intent::construct(kIntentAction);
		auto resolutions = package_manager.queryIntentServices(
		    intent, PackageManager::GET_META_DATA | PackageManager::GET_SHARED_LIBRARY_FILES);
		if (resolutions.isNull() || resolutions.size() == 0) {
			U_LOG_E("Could not find runtime package for %s: no OpenXR runtime services are visible", clazz_name);
			return {};
		}

		for (int32_t i = 0; i < resolutions.size(); ++i) {
			wrap::android::content::pm::ResolveInfo resolution{resolutions.get(i)};
			auto service = resolution.getServiceInfo();
			if (service.isNull()) {
				continue;
			}
			auto app_info = service.getApplicationInfo();
			if (app_info.isNull()) {
				continue;
			}
			auto clazz = loadClassFromPackage(app_info, application_context, clazz_name);
			if (clazz.isNull()) {
				continue;
			}
			if (needs_qiyu_sdk) {
				const std::string native_library_dir = app_info.getNativeLibraryDir();
				const char *qiyu_libraries[] = {
				    "libqiyu_bridge.so",
				    "libqiyuapi.so",
				    "libqiyivrsdkcore.so",
				    "libsxrapi.so",
				    "libashreader.so",
				};
				bool has_qiyu_sdk = !native_library_dir.empty();
				for (const char *library : qiyu_libraries) {
					const std::string path = native_library_dir + "/" + library;
					if (access(path.c_str(), R_OK) != 0) {
						has_qiyu_sdk = false;
						break;
					}
				}
				if (!has_qiyu_sdk) {
					U_LOG_I("Skipping runtime package %s for %s: Qiyu SDK libraries are missing",
					        service.getPackageName().c_str(), clazz_name);
					continue;
				}
			}
			return app_info;
		}
	} catch (std::exception const &e) {
		U_LOG_E("Could not find runtime package containing %s: %s", clazz_name, e.what());
	}

	U_LOG_E("No installed OpenXR runtime package contains class %s", clazz_name);
	return {};
}

static wrap::java::lang::Class
loadClassFromLoadedRuntimeApk(jobject application_context, const char *clazz_name)
{
	const std::string runtime_source_dir = getRuntimeSourceDir();
	const std::string native_library_dir = getRuntimeNativeLibraryDir();
	if (runtime_source_dir.empty() || native_library_dir.empty()) {
		U_LOG_E("Could not determine runtime APK or native library path for class %s", clazz_name);
		return {};
	}

	const std::string runtime_apk_path = runtime_source_dir + "/base.apk";
	return loadClassFromApkWithNativePath(
	    application_context, runtime_apk_path.c_str(), clazz_name, native_library_dir);
}

wrap::java::lang::Class
loadClassFromRuntimeApk(jobject application_context, const char *clazz_name)
{
	if (!application_context) {
		U_LOG_E("Could not load class %s, invalid context", clazz_name);
		return {};
	}

	if (!runtimeLibraryIsLoaderNamed()) {
		auto clazz = loadClassFromLoadedRuntimeApk(application_context, clazz_name);
		if (!clazz.isNull()) {
			return clazz;
		}
	}

	auto app_info = getRuntimeAppInfoForClass(application_context, clazz_name);
	if (!app_info.isNull()) {
		auto clazz = loadClassFromPackage(app_info, application_context, clazz_name);
		if (!clazz.isNull()) {
			return clazz;
		}
	}

	return runtimeLibraryIsLoaderNamed() ? loadClassFromLoadedRuntimeApk(application_context, clazz_name)
	                                     : wrap::java::lang::Class{};
}

std::string
getRuntimeNativeLibraryDir(jobject application_context, const char *clazz_name)
{
	if (!runtimeLibraryIsLoaderNamed()) {
		return ::xrt::auxiliary::android::getRuntimeNativeLibraryDir();
	}

	auto app_info = getRuntimeAppInfoForClass(application_context, clazz_name);
	if (!app_info.isNull()) {
		const std::string native_library_dir = app_info.getNativeLibraryDir();
		if (!native_library_dir.empty()) {
			return native_library_dir;
		}
		U_LOG_E("Runtime package containing %s has no native library directory", clazz_name);
	}

	if (runtimeLibraryIsLoaderNamed()) {
		return {};
	}

	return ::xrt::auxiliary::android::getRuntimeNativeLibraryDir();
}

} // namespace xrt::auxiliary::android


extern "C" jclass
android_get_runtime_class(struct _JavaVM *vm, void *application_context, const char *class_name)
{
	return get_cached_runtime_class(static_cast<JavaVM *>(vm), static_cast<jobject>(application_context), class_name);
}

extern "C" jclass
android_get_activity_class(struct _JavaVM *vm, void *activity, const char *class_name)
{
	if (vm == nullptr || activity == nullptr || class_name == nullptr) {
		U_LOG_E("Invalid arguments for loading a class from the Activity ClassLoader");
		return nullptr;
	}
	jni::init(vm);
	JNIEnv *env = jni::env();
	if (env == nullptr) {
		U_LOG_E("Could not access Java environment while loading Activity class %s", class_name);
		return nullptr;
	}
	jclass activity_class = env->GetObjectClass(static_cast<jobject>(activity));
	if (activity_class == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not inspect Activity while loading class %s", class_name);
		return nullptr;
	}
	jmethodID get_class_loader = env->GetMethodID(activity_class, "getClassLoader", "()Ljava/lang/ClassLoader;");
	if (get_class_loader == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not get Activity ClassLoader");
		env->DeleteLocalRef(activity_class);
		return nullptr;
	}
	jobject class_loader = env->CallObjectMethod(static_cast<jobject>(activity), get_class_loader);
	if (class_loader == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not obtain Activity ClassLoader");
		env->DeleteLocalRef(activity_class);
		return nullptr;
	}
	jclass loader_class = env->FindClass("java/lang/ClassLoader");
	jmethodID load_class = loader_class == nullptr ? nullptr
	                                              : env->GetMethodID(loader_class, "loadClass",
	                                                                 "(Ljava/lang/String;)Ljava/lang/Class;");
	jstring name = env->NewStringUTF(class_name);
	jobject clazz = load_class == nullptr || name == nullptr
	                    ? nullptr
	                    : env->CallObjectMethod(class_loader, load_class, name);
	if (clazz == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not load class %s from Activity ClassLoader", class_name);
	}
	jclass global_class = clazz == nullptr ? nullptr : static_cast<jclass>(env->NewGlobalRef(clazz));
	if (name != nullptr) {
		env->DeleteLocalRef(name);
	}
	if (clazz != nullptr) {
		env->DeleteLocalRef(clazz);
	}
	if (loader_class != nullptr) {
		env->DeleteLocalRef(loader_class);
	}
	if (class_loader != nullptr) {
		env->DeleteLocalRef(class_loader);
	}
	env->DeleteLocalRef(activity_class);
	return global_class;
}

extern "C" bool
android_call_runtime_activity_boolean_method(struct _JavaVM *vm,
                                             void *application_context,
                                             const char *class_name,
                                             const char *method_name,
                                             void *activity,
                                             bool *out_result)
{
	if (out_result != nullptr) {
		*out_result = false;
	}
	if (vm == nullptr || application_context == nullptr || class_name == nullptr || method_name == nullptr ||
	    activity == nullptr || out_result == nullptr) {
		U_LOG_E("Invalid arguments for loading runtime Java class %s", class_name ? class_name : "(null)");
		return false;
	}

	jni::init(vm);
	struct CachedMethod
	{
		jclass clazz;
		jmethodID method;
	};
	static std::mutex cache_mutex;
	static std::unordered_map<std::string, CachedMethod> cache;
	const std::string key = std::string(class_name) + "#" + method_name;
	CachedMethod cached{};
	{
		std::lock_guard<std::mutex> lock(cache_mutex);
		auto it = cache.find(key);
		if (it == cache.end()) {
			jclass global_class = get_cached_runtime_class(
			    static_cast<JavaVM *>(vm), static_cast<jobject>(application_context), class_name);
			if (global_class == nullptr) {
				return false;
			}
			JNIEnv *env = jni::env();
			jmethodID method = env->GetStaticMethodID(
			    global_class, method_name, "(Landroid/app/Activity;Ljava/lang/String;)Z");
			if (method == nullptr || env->ExceptionCheck()) {
				env->ExceptionDescribe();
				env->ExceptionClear();
				U_LOG_E("Could not find static Activity method %s on runtime class %s", method_name, class_name);
				return false;
			}
			it = cache.emplace(key, CachedMethod{global_class, method}).first;
		}
		cached = it->second;
	}

	JNIEnv *env = jni::env();
	if (env == nullptr) {
		U_LOG_E("Could not access Java environment while invoking runtime class %s", class_name);
		return false;
	}

	const std::string native_library_dir =
	    xrt::auxiliary::android::getRuntimeNativeLibraryDir(static_cast<jobject>(application_context), class_name);
	if (native_library_dir.empty()) {
		U_LOG_E("Could not determine Runtime native library directory");
		return false;
	}
	jstring native_library_dir_string = env->NewStringUTF(native_library_dir.c_str());
	if (native_library_dir_string == nullptr || env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Could not create Runtime native library directory string");
		return false;
	}
	const jboolean result = env->CallStaticBooleanMethod(
	    cached.clazz, cached.method, static_cast<jobject>(activity), native_library_dir_string);
	env->DeleteLocalRef(native_library_dir_string);
	if (env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Static method %s on runtime class %s failed", method_name, class_name);
		return false;
	}
	*out_result = result == JNI_TRUE;
	return true;
}

extern "C" bool
android_call_runtime_activity_int_boolean_method(struct _JavaVM *vm,
                                                 void *application_context,
                                                 const char *class_name,
                                                 const char *method_name,
                                                 void *activity,
                                                 int argument,
                                                 bool *out_result)
{
	if (out_result != nullptr) {
		*out_result = false;
	}
	if (vm == nullptr || application_context == nullptr || class_name == nullptr || method_name == nullptr ||
	    activity == nullptr || out_result == nullptr) {
		U_LOG_E("Invalid arguments for loading runtime Java class %s", class_name ? class_name : "(null)");
		return false;
	}

	jni::init(vm);
	struct CachedMethod
	{
		jclass clazz;
		jmethodID method;
	};
	static std::mutex cache_mutex;
	static std::unordered_map<std::string, CachedMethod> cache;
	const std::string key = std::string(class_name) + "#" + method_name + "(I)Z";
	CachedMethod cached{};
	{
		std::lock_guard<std::mutex> lock(cache_mutex);
		auto it = cache.find(key);
		if (it == cache.end()) {
			jclass global_class = get_cached_runtime_class(
			    static_cast<JavaVM *>(vm), static_cast<jobject>(application_context), class_name);
			if (global_class == nullptr) {
				return false;
			}
			JNIEnv *env = jni::env();
			jmethodID method = env->GetStaticMethodID(
			    global_class, method_name, "(Landroid/app/Activity;I)Z");
			if (method == nullptr || env->ExceptionCheck()) {
				env->ExceptionDescribe();
				env->ExceptionClear();
				U_LOG_E("Could not find static Activity/int method %s on runtime class %s", method_name, class_name);
				return false;
			}
			it = cache.emplace(key, CachedMethod{global_class, method}).first;
		}
		cached = it->second;
	}

	JNIEnv *env = jni::env();
	if (env == nullptr) {
		U_LOG_E("Could not access Java environment while invoking runtime class %s", class_name);
		return false;
	}
	const jboolean result = env->CallStaticBooleanMethod(
	    cached.clazz, cached.method, static_cast<jobject>(activity), static_cast<jint>(argument));
	if (env->ExceptionCheck()) {
		env->ExceptionDescribe();
		env->ExceptionClear();
		U_LOG_E("Static method %s on runtime class %s failed", method_name, class_name);
		return false;
	}
	*out_result = result == JNI_TRUE;
	return true;
}


void *
android_load_class_from_package(struct _JavaVM *vm,
                                const char *pkgname,
                                void *application_context,
                                const char *classname)
{
	using namespace xrt::auxiliary::android;
	jni::init(vm);
	Context context((jobject)application_context);
	auto info = getAppInfo(pkgname, (jobject)application_context);
	if (info.isNull()) {
		U_LOG_E("Could not get application info for package '%s'", pkgname);
		return nullptr;
	}
	auto clazz = loadClassFromPackage(info, (jobject)application_context, classname);
	if (clazz.isNull()) {
		U_LOG_E("Could not load class '%s' from package '%s'", classname, pkgname);
		return nullptr;
	}
	return clazz.object().getHandle();
}
