package org.freedesktop.monado.openxr_runtime;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.Application;
import android.content.ActivityNotFoundException;
import android.content.ComponentName;
import android.content.Intent;
import android.content.res.AssetManager;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.lang.reflect.Array;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;

public final class QiyuRuntimeBootstrap {
    private static final String TAG = "QiyuRuntimeBootstrap";
    // Let OVRPlugin replace its pre-initialization instance before releasing the process-scoped SDK.
    private static final long QIYU_RELEASE_DELAY_MS = 2000;
    private static final long RETURN_HOME_DELAY_MS = 175;
    private static final Handler MAIN_HANDLER = new Handler(Looper.getMainLooper());
    private static final Runnable RELEASE_QIYU_SDK = QiyuRuntimeBootstrap::nativeReleaseIfPending;
    private static final Runnable RETURN_HOME = QiyuRuntimeBootstrap::returnHomeIfAppropriate;
    private static final Runnable QIYU_SDK_RELEASED = QiyuRuntimeBootstrap::scheduleHomeReturn;
    private static boolean bridgeLoaded;
    private static boolean dexInjected;
    private static volatile Activity qiyuActivity;
    private static volatile String qiyuHostPackage;
    private static volatile boolean qiyuActivityFinishing;
    private static Application lifecycleApplication;
    private static final Application.ActivityLifecycleCallbacks ACTIVITY_LIFECYCLE_CALLBACKS =
            new Application.ActivityLifecycleCallbacks() {
                @Override
                public void onActivityCreated(Activity activity, android.os.Bundle state) {}

                @Override
                public void onActivityStarted(Activity activity) {}

                @Override
                public void onActivityResumed(Activity activity) {
                    if (activity == qiyuActivity) {
                        qiyuActivityFinishing = false;
                        MAIN_HANDLER.removeCallbacks(RELEASE_QIYU_SDK);
                        MAIN_HANDLER.removeCallbacks(RETURN_HOME);
                        nativeActivityResumed(activity);
                    }
                }

                @Override
                public void onActivityPaused(Activity activity) {
                    if (activity == qiyuActivity) {
                        nativeActivityPaused(activity);
                    }
                }

                @Override
                public void onActivityStopped(Activity activity) {}

                @Override
                public void onActivitySaveInstanceState(Activity activity, android.os.Bundle state) {}

                @Override
                public void onActivityDestroyed(Activity activity) {
                    if (activity == qiyuActivity) {
                        qiyuActivityFinishing = activity.isFinishing();
                        Log.i(TAG, "Host Activity destroyed; finishing=" + qiyuActivityFinishing);
                        boolean sdkReleased = nativeActivityDestroyed(activity);
                        if (sdkReleased) {
                            scheduleHomeReturn();
                        }
                        qiyuActivity = null;
                    }
                }
            };

    private QiyuRuntimeBootstrap() {}

    public static synchronized boolean initializeQiyuSdk(Activity activity, String runtimeNativeLibraryDir) {
        try {
            File clientNativeLibraryDir =
                    new File(activity.getFilesDir(), "qiyu-native-libs");
            if (!dexInjected) {
                addRuntimeAssetsToClientAssetManager(activity, runtimeNativeLibraryDir);
                copyRuntimeNativeLibraries(runtimeNativeLibraryDir, clientNativeLibraryDir);
                addRuntimeDexToClientLoader(
                        activity.getClassLoader(), runtimeNativeLibraryDir, clientNativeLibraryDir,
                        activity.getCodeCacheDir());
                dexInjected = true;
            }
            Class<?> clientBootstrap = activity.getClassLoader().loadClass(QiyuRuntimeBootstrap.class.getName());
            Method initialize = clientBootstrap.getMethod(
                    "initializeQiyuSdkFromClient", Activity.class, String.class);
            return (Boolean) initialize.invoke(null, activity, clientNativeLibraryDir.getAbsolutePath());
        } catch (ReflectiveOperationException | IOException e) {
            Throwable cause = e instanceof InvocationTargetException
                    ? ((InvocationTargetException) e).getCause()
                    : e;
            throw new IllegalStateException("Could not initialize Qiyu SDK from the client ClassLoader", cause);
        }
    }

    public static synchronized boolean initializeQiyuSdkFromClient(
            Activity activity, String runtimeNativeLibraryDir) {
        qiyuActivity = activity;
        qiyuHostPackage = activity.getPackageName();
        qiyuActivityFinishing = false;
        MAIN_HANDLER.removeCallbacks(RETURN_HOME);
        registerActivityLifecycleCallbacks(activity.getApplication());
        if (!bridgeLoaded) {
            System.load(new File(runtimeNativeLibraryDir, "libashreader.so").getAbsolutePath());
            System.load(new File(runtimeNativeLibraryDir, "libsxrapi.so").getAbsolutePath());
            System.load(new File(runtimeNativeLibraryDir, "libqiyivrsdkcore.so").getAbsolutePath());
            System.load(new File(runtimeNativeLibraryDir, "libqiyuapi.so").getAbsolutePath());
            System.load(new File(runtimeNativeLibraryDir, "libqiyu_bridge.so").getAbsolutePath());
            bridgeLoaded = true;
        }
        try {
            Class.forName("com.qualcomm.sxrapi.SxrApi", true, QiyuRuntimeBootstrap.class.getClassLoader());
        } catch (ClassNotFoundException e) {
            throw new IllegalStateException("Qiyu SXR Java API is unavailable", e);
        }
        MAIN_HANDLER.removeCallbacks(RELEASE_QIYU_SDK);
        return nativeInitializeQiyuSdk(activity);
    }

    private static void registerActivityLifecycleCallbacks(Application application) {
        if (lifecycleApplication == application) {
            return;
        }
        if (lifecycleApplication != null) {
            lifecycleApplication.unregisterActivityLifecycleCallbacks(ACTIVITY_LIFECYCLE_CALLBACKS);
        }
        application.registerActivityLifecycleCallbacks(ACTIVITY_LIFECYCLE_CALLBACKS);
        lifecycleApplication = application;
    }

    public static boolean scheduleQiyuSdkRelease() {
        MAIN_HANDLER.removeCallbacks(RELEASE_QIYU_SDK);
        return MAIN_HANDLER.postDelayed(RELEASE_QIYU_SDK, QIYU_RELEASE_DELAY_MS);
    }

    public static void onQiyuSdkReleased() {
        Log.i(TAG, "Qiyu SDK release completed; checking host Activity");
        if (!MAIN_HANDLER.post(QIYU_SDK_RELEASED)) {
            Log.e(TAG, "Could not post Qiyu SDK release completion");
        }
    }

    private static void scheduleHomeReturn() {
        Activity activity = qiyuActivity;
        boolean activityFinishing = activity != null && activity.isFinishing();
        qiyuActivityFinishing = qiyuActivityFinishing || activityFinishing;
        Log.i(TAG, "Checking post-release foreground; host Activity finishing=" + qiyuActivityFinishing);
        if (lifecycleApplication == null || qiyuHostPackage == null) {
            Log.e(TAG, "Cannot check foreground task without the host Application");
            return;
        }
        MAIN_HANDLER.removeCallbacks(RETURN_HOME);
        if (!MAIN_HANDLER.postDelayed(RETURN_HOME, RETURN_HOME_DELAY_MS)) {
            Log.e(TAG, "Could not schedule return to the Qiyu Home activity");
        }
    }

    private static void returnHomeIfAppropriate() {
        Application application = lifecycleApplication;
        String hostPackage = qiyuHostPackage;
        if (application == null || hostPackage == null) {
            return;
        }

        Intent homeIntent = new Intent(Intent.ACTION_MAIN);
        homeIntent.addCategory(Intent.CATEGORY_HOME);
        homeIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED);
        ComponentName homeActivity = homeIntent.resolveActivity(application.getPackageManager());
        ActivityManager activityManager =
                (ActivityManager) application.getSystemService(Activity.ACTIVITY_SERVICE);
        if (activityManager == null) {
            Log.e(TAG, "Could not inspect the foreground task before returning home");
            return;
        }

        final ActivityManager.RunningTaskInfo foregroundTask;
        try {
            List<ActivityManager.RunningTaskInfo> tasks = activityManager.getRunningTasks(1);
            if (tasks == null || tasks.isEmpty() || tasks.get(0).topActivity == null) {
                Log.w(TAG, "Foreground task is unavailable; skipping automatic Home launch");
                return;
            }
            foregroundTask = tasks.get(0);
        } catch (SecurityException e) {
            Log.w(TAG, "Cannot inspect the foreground task; skipping automatic Home launch", e);
            return;
        }

        ComponentName topActivity = foregroundTask.topActivity;
        boolean hostIsForeground = hostPackage.equals(topActivity.getPackageName());
        boolean homeIsForeground = homeActivity != null && homeActivity.equals(topActivity);
        Log.i(TAG, "Post-release foreground=" + topActivity.flattenToShortString()
                + ", hostFinishing=" + qiyuActivityFinishing);
        if (!homeIsForeground && !hostIsForeground) {
            Log.i(TAG, "Another application is foreground; skipping automatic Home launch");
            return;
        }

        try {
            application.startActivity(homeIntent);
            Log.i(TAG, "Started the default Home activity after Qiyu SDK release");
        } catch (ActivityNotFoundException | SecurityException e) {
            Log.e(TAG, "Could not start the default Home activity", e);
        }
    }

    public static boolean startControllerVibrationOnUiThread(int controllerMask, float amplitude, float duration) {
        Activity activity = qiyuActivity;
        if (activity == null) {
            return false;
        }
        activity.runOnUiThread(() -> nativeStartControllerVibration(controllerMask, amplitude, duration));
        return true;
    }

    private static void copyRuntimeNativeLibraries(String sourceDirectory, File destinationDirectory)
            throws IOException {
        if (!destinationDirectory.isDirectory() && !destinationDirectory.mkdirs()) {
            throw new IOException("Could not create Qiyu native library directory " + destinationDirectory);
        }
        String[] libraries = {"libsxrapi.so", "libashreader.so", "libqiyivrsdkcore.so", "libqiyuapi.so",
                "libqiyu_bridge.so"};
        byte[] buffer = new byte[16 * 1024];
        for (String library : libraries) {
            File source = new File(sourceDirectory, library);
            File destination = new File(destinationDirectory, library);
            if (!source.isFile() || !source.canRead()) {
                throw new IOException("Qiyu native library is unavailable: " + source);
            }
            try (FileInputStream input = new FileInputStream(source);
                    FileOutputStream output = new FileOutputStream(destination, false)) {
                int bytesRead;
                while ((bytesRead = input.read(buffer)) != -1) {
                    output.write(buffer, 0, bytesRead);
                }
            }
        }
    }

    private static void addRuntimeDexToClientLoader(ClassLoader clientLoader, String runtimeNativeLibraryDir,
            File clientNativeLibraryDir, File optimizedDirectory) {
        try {
            synchronized (clientLoader) {
                File runtimeApk = getRuntimeApk(runtimeNativeLibraryDir);
                Class<?> dexPathListClass = Class.forName("dalvik.system.DexPathList");
                Constructor<?> constructor = dexPathListClass.getDeclaredConstructor(
                        ClassLoader.class, String.class, String.class, File.class);
                constructor.setAccessible(true);
                Object runtimeElementsForClient = constructor.newInstance(
                        clientLoader, runtimeApk.getAbsolutePath(), clientNativeLibraryDir.getAbsolutePath(),
                        optimizedDirectory);
                Field pathListField = findField(clientLoader.getClass(), "pathList");
                Object clientPathList = pathListField.get(clientLoader);
                Field elementsField = findField(runtimeElementsForClient.getClass(), "dexElements");
                Object[] runtimeElements = (Object[]) elementsField.get(runtimeElementsForClient);
                Object[] clientElements = (Object[]) elementsField.get(clientPathList);
                Object[] combined = (Object[]) Array.newInstance(
                        clientElements.getClass().getComponentType(),
                        clientElements.length + runtimeElements.length);
                System.arraycopy(clientElements, 0, combined, 0, clientElements.length);
                System.arraycopy(runtimeElements, 0, combined, clientElements.length, runtimeElements.length);
                elementsField.set(clientPathList, combined);

                Field nativeDirectoriesField = findField(clientPathList.getClass(), "nativeLibraryDirectories");
                Field nativeElementsField = findField(clientPathList.getClass(), "nativeLibraryPathElements");
                List<?> clientDirectories = (List<?>) nativeDirectoriesField.get(clientPathList);
                List<?> runtimeDirectories = (List<?>) nativeDirectoriesField.get(runtimeElementsForClient);
                List<Object> combinedDirectories = new ArrayList<>(clientDirectories);
                for (Object directory : runtimeDirectories) {
                    if (!combinedDirectories.contains(directory)) {
                        combinedDirectories.add(directory);
                    }
                }
                nativeDirectoriesField.set(clientPathList, combinedDirectories);

                Object[] clientNativeElements = (Object[]) nativeElementsField.get(clientPathList);
                Object[] runtimeNativeElements = (Object[]) nativeElementsField.get(runtimeElementsForClient);
                Object[] combinedNativeElements = (Object[]) Array.newInstance(
                        clientNativeElements.getClass().getComponentType(),
                        clientNativeElements.length + runtimeNativeElements.length);
                System.arraycopy(clientNativeElements, 0, combinedNativeElements, 0, clientNativeElements.length);
                System.arraycopy(
                        runtimeNativeElements, 0, combinedNativeElements, clientNativeElements.length,
                        runtimeNativeElements.length);
                nativeElementsField.set(clientPathList, combinedNativeElements);
            }
        } catch (ReflectiveOperationException | ClassCastException e) {
            throw new IllegalStateException("Could not expose Runtime DEX classes to the client ClassLoader", e);
        }
    }

    private static void addRuntimeAssetsToClientAssetManager(Activity activity, String runtimeNativeLibraryDir) {
        File runtimeApk = getRuntimeApk(runtimeNativeLibraryDir);
        if (!runtimeApk.isFile()) {
            throw new IllegalStateException("Qiyu runtime APK is unavailable: " + runtimeApk);
        }
        try {
            Method addAssetPath = AssetManager.class.getDeclaredMethod("addAssetPath", String.class);
            addAssetPath.setAccessible(true);
            int cookie = (Integer) addAssetPath.invoke(activity.getAssets(), runtimeApk.getAbsolutePath());
            if (cookie == 0) {
                throw new IllegalStateException("Could not add Qiyu runtime assets from " + runtimeApk);
            }
            Log.i(TAG, "Added Qiyu runtime assets to host AssetManager");
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Could not expose Qiyu runtime assets to the host AssetManager", e);
        }
    }

    private static File getRuntimeApk(String runtimeNativeLibraryDir) {
        File libraryDirectory = new File(runtimeNativeLibraryDir).getParentFile();
        File applicationDirectory = libraryDirectory == null ? null : libraryDirectory.getParentFile();
        if (applicationDirectory == null) {
            throw new IllegalStateException("Invalid Qiyu runtime native library directory: "
                    + runtimeNativeLibraryDir);
        }
        return new File(applicationDirectory, "base.apk");
    }

    private static Field findField(Class<?> type, String name) throws NoSuchFieldException {
        for (Class<?> current = type; current != null; current = current.getSuperclass()) {
            try {
                Field field = current.getDeclaredField(name);
                field.setAccessible(true);
                return field;
            } catch (NoSuchFieldException ignored) {
                // Continue through the ClassLoader hierarchy.
            }
        }
        throw new NoSuchFieldException(name);
    }

    public static native boolean nativeInitializeQiyuSdk(Activity activity);
    public static native boolean nativeGetDeviceInfo(int[] dimensions, float[] frusta);
    public static native boolean nativePredictHeadPose(float predictionMs, float[] pose, long[] metadata);
    public static native boolean nativeGetControllerData(float[] values, int[] states);
    public static native boolean nativeStartControllerVibration(int controllerMask, float amplitude, float duration);
    public static native boolean nativeStartVR(long nativeWindow, float[] trackingOffset);
    public static native boolean nativeSubmitFrame(int leftTexture, int rightTexture, float[] pose,
                                                   long[] metadata, float deltaTime);
    public static native boolean nativeSubmitDirectFrame(int texture, float[] pose, long[] metadata,
                                                          float deltaTime, boolean flipY);
    public static native boolean nativeEndVR();
    public static native boolean nativeRelease();
    public static native boolean nativeReleaseIfPending();
    public static native boolean nativeActivityPaused(Activity activity);
    public static native boolean nativeActivityResumed(Activity activity);
    public static native boolean nativeActivityDestroyed(Activity activity);
    public static boolean setQiyuFoveationLevel(Activity activity, int level) {
        try {
            Class<?> clientBootstrap = activity.getClassLoader().loadClass(QiyuRuntimeBootstrap.class.getName());
            Method setFoveationLevel = clientBootstrap.getMethod("nativeSetFoveationLevel", int.class);
            return (Boolean) setFoveationLevel.invoke(null, level);
        } catch (ReflectiveOperationException e) {
            Throwable cause = e instanceof InvocationTargetException
                    ? ((InvocationTargetException) e).getCause()
                    : e;
            throw new IllegalStateException("Could not apply Qiyu foveation through the client ClassLoader", cause);
        }
    }
    public static native boolean nativeSetFoveationLevel(int level);
}
