// Copyright 2026, Monado contributors.
// SPDX-License-Identifier: BSL-1.0

#pragma once

#include <stdbool.h>

#include <jni.h>

#include <xrt/xrt_config_os.h>

#ifdef XRT_OS_ANDROID

#ifdef __cplusplus
extern "C" {
#endif

struct _JavaVM;

jclass
android_get_runtime_class(struct _JavaVM *vm, void *application_context, const char *class_name);

jclass
android_get_activity_class(struct _JavaVM *vm, void *activity, const char *class_name);

bool
android_call_runtime_activity_boolean_method(struct _JavaVM *vm,
                                             void *application_context,
                                             const char *class_name,
                                             const char *method_name,
                                             void *activity,
                                             bool *out_result);

bool
android_call_runtime_activity_int_boolean_method(struct _JavaVM *vm,
                                                 void *application_context,
                                                 const char *class_name,
                                                 const char *method_name,
                                                 void *activity,
                                                 int argument,
                                                 bool *out_result);

#ifdef __cplusplus
}
#endif

#endif // XRT_OS_ANDROID
