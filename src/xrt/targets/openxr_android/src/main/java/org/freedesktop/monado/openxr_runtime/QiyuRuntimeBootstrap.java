package org.freedesktop.monado.openxr_runtime;

import android.app.Activity;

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
    private static boolean bridgeLoaded;
    private static boolean dexInjected;
    private static volatile Activity qiyuActivity;

    private QiyuRuntimeBootstrap() {}

    public static synchronized boolean initializeQiyuSdk(Activity activity, String runtimeNativeLibraryDir) {
        try {
            File clientNativeLibraryDir =
                    new File(activity.getFilesDir(), "qiyu-native-libs");
            if (!dexInjected) {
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
        return nativeInitializeQiyuSdk(activity);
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
                File runtimeApk =
                        new File(new File(runtimeNativeLibraryDir).getParentFile().getParentFile(), "base.apk");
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
    public static native float nativePredictDisplayTime();
    public static native boolean nativePredictHeadPose(float predictionMs, float[] pose, long[] metadata);
    public static native boolean nativeGetControllerData(float[] values, int[] states);
    public static native boolean nativeStartControllerVibration(int controllerMask, float amplitude, float duration);
    public static native boolean nativeStartVR(long nativeWindow, float[] trackingOffset);
    public static native boolean nativeSubmitFrame(int leftTexture, int rightTexture, float[] pose,
                                                   long[] metadata, float deltaTime);
    public static native boolean nativeEndVR();
    public static native boolean nativeRelease();
}
