# Monado for QIYU

本项目是在 Monado/OpenXR 运行时基础上，为 Qiyu 头显进行 Android 进程内移植与适配的分支。
主要目标是在兼容现有 OpenXR 应用生态的同时，接入 Qiyu Native SDK，并将 Monado 的合成器输出提交到 Qiyu Runtime。

> 当前分支：`qiyu-inprocess-runtime`

## 移植范围

本次移植新增了以下能力：

- 新增 `qiyu` 头显与手柄设备驱动，提供头部姿态、左/右控制器、手柄速度与振动输出。
- 在 Android 进程内启动、暂停、恢复和停止 Qiyu VR 会话，并在会话生命周期结束后恢复主界面。
- 从 Monado 合成器获取 Vulkan/OpenGL 输出，转换为 Qiyu 可接收的图像，并完成每帧提交。
- 默认使用标准合成路径；可选的实验性 direct projection 会对符合条件的单层双眼 projection 直接提交双层 GLES swapchain 图像至 Qiyu SXR，绕过常规合成器输出和时间扭曲。
- 支持输出槽队列、Vulkan fence/CPU fence 同步、AHardwareBuffer/EGL 互操作、sRGB 色彩编码及背压控制。
- 为视网膜分辨率、全屏渲染比例、摇杆和触发器映射、手柄输入、控制器速度和地面高度修正进行了适配。
- 增加 Qiyu SDK recenter、foveation/performance settings 和已知兼容性桩，减少与常见 OpenXR 应用插件的冲突。
- 为旧式 Oculus 参考空间、Android 进程内会话状态及插件加载兼容性补充了迁移逻辑。

## 构建产物

Gradle Android 应用提供两个部署类型：

- `inProcess`：在宿主应用进程内加载运行时，应用名为 `Qiyu OpenXR Runtime`。
- `outOfProcess`：保留原有 Monado 独立进程部署模式，应用名为 `Monado XR`。

启用 Qiyu SDK 时，构建仅生成 `arm64-v8a` 产物：

```powershell
.\gradlew.bat `
  :src:xrt:targets:openxr_android:assembleInProcessDebug `
  "-PqiyuNativeSdkDir=C:/path/to/QiyuNativeSDK/QiyuNativeSDK"
```

发行包使用调试或 Release 版本对应的 SDK AAR：

- `qiyuapi-v8a-debug/release.aar`
- `qiyivrsdkcore-v8a-debug/release.aar`
- `sxrApi-v8a-debug/release.aar`

SDK 根目录下还必须包含：

- `Include/QiyuApi.h`
- 对应平台和构建类型所需的 Native SDK 文件

Release APK 的固定 application ID 为：

```text
org.freedesktop.monado.openxr_runtime.in_process.qiyu_release
```

该分支不包含受分发限制的 Qiyu 私有 SDK；构建机器需要自行准备 SDK，并通过 `-PqiyuNativeSdkDir` 指定根目录。

## CMake 构建选项

主要新增选项如下：

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `XRT_BUILD_DRIVER_QIYU` | `OFF` | 编译 Qiyu 驱动和桥接库，仅支持 Android |
| `QIYU_NATIVE_SDK_DIR` | 空 | Qiyu Native SDK 根目录 |
| `XRT_BUILD_QIYU_DIRECT_SUBMIT` | `OFF` | 启用实验性的 Qiyu direct projection 提交 |

配置 Qiyu Native SDK 的 Android Gradle 构建默认使用标准合成路径。需要测试实验性的 direct projection 时显式启用：

```powershell
-PqiyuDirectSubmit=true
```

Debug 和 Release 构建会分别选择 SDK 的 Debug/Release AAR。

## Android 进程内加载

进程内适配由 `QiyuRuntimeBootstrap` 和原生 `qiyu_bridge` 共同完成：

1. 从运行时 APK 提取并复制 SDK Native Library。
2. 将宿主客户端的资源和 Dex 加载至运行时加载器可访问的目录。
3. 按依赖顺序加载 `libashreader.so`、`libsxrapi.so`、`libqiyivrsdkcore.so`、`libqiyuapi.so` 和 `libqiyu_bridge.so`。
4. 将宿主 `Activity` 注册到生命周期回调，并同步暂停、恢复和销毁状态。
5. 在 SDK 释放后延迟检查前台任务，避免插件初始化时提前卸载 SDK，并在需要时返回 Qiyu Home。

相关实现位于：

- [`QiyuRuntimeBootstrap.java`](src/xrt/targets/openxr_android/src/main/java/org/freedesktop/monado/openxr_runtime/QiyuRuntimeBootstrap.java)
- [`qiyu_bridge.cpp`](src/xrt/drivers/qiyu/qiyu_bridge.cpp)
- [`qiyu_device.cpp`](src/xrt/drivers/qiyu/qiyu_device.cpp)

## 核心数据流与时序

### Android 进程内运行时生命周期

```mermaid
sequenceDiagram
    participant App as OpenXR 应用
    participant Loader as OpenXR Loader
    participant Java as QiyuRuntimeBootstrap
    participant Bridge as qiyu_bridge
    participant SDK as Qiyu Native SDK
    participant Monado as Monado 运行时

    App->>Loader: 加载 OpenXR Runtime
    Loader->>Java: initializeQiyuSdk(Activity)
    Java->>Java: 注入资源、Native Library 与 Dex
    Java->>Bridge: 加载 libqiyu_bridge.so
    Bridge->>SDK: 初始化 SXR/Qiyu API
    Java->>Monado: nativeInitializeQiyuSdk(Activity)
    Monado->>SDK: 注册设备与活动生命周期
    App->>Monado: xrBeginSession / xrBeginFrame
    Monado->>Bridge: 启动或恢复 VR
    Bridge->>SDK: StartVR / Resume VR

    App->>Monado: xrEndFrame
    Monado->>Monado: 等待合成器完成本帧
    Monado->>Bridge: 提交输出槽
    Bridge->>SDK: SubmitFrame

    App->>Monado: xrEndSession
    Monado->>Bridge: Pause / Stop VR
    Bridge->>SDK: EndVR
    Monado-->>Java: 安排 SDK 延迟释放
    Java->>SDK: Release
    Java->>Java: 检查前台任务并按需返回 Home
```

### 双眼 swapchain 提交数据流

```mermaid
flowchart LR
    A[OpenXR 应用] -->|xrAcquireSwapchainImage| B[Monado swapchain]
    B --> C[Compositor 渲染左/右眼]
    C --> D[Vulkan 命令与输出槽]
    D --> E[等待 fence / EGL 同步]
    E --> F[Qiyu Native Buffer]
    F --> G[qiyu_device 输出队列]
    G --> H[qiyu_bridge JNI]
    H --> I[Qiyu SDK SubmitFrame]
    I --> J[头显显示]
```

默认提交路径使用左右眼独立输出槽，并由提交线程和 fence 线程分工：

```mermaid
sequenceDiagram
    participant App as 应用 swapchain
    participant Comp as Monado Compositor
    participant Slot as 输出槽
    participant Submit as 提交线程
    participant Fence as fence 线程
    participant SDK as Qiyu SDK

    App->>Comp: 提交本帧左右眼图像
    Comp->>Slot: 获取空闲 slot
    Slot->>Slot: 保存 VkImage、frame_id 与快照
    Comp->>Slot: 结束录制并生成 Vulkan/CPU fence
    Slot->>Submit: 入队 OutputPacket
    Submit->>Fence: 等待 GPU 或 EGL fence
    Fence-->>Submit: fence 已满足
    Submit->>SDK: submitFrame(slot, frame_id)
    SDK-->>Submit: 接受或拒绝本帧
    Submit->>Slot: 标记完成并释放槽
```

### Direct projection 提交

`XRT_BUILD_QIYU_DIRECT_SUBMIT` 默认关闭（Gradle 可用 `-PqiyuDirectSubmit=true` 显式启用）。启用后，当应用提交恰好一个不透明双眼 projection layer，且左右眼使用同一张双层 swapchain 图像时，运行时直接将该图像交给 Qiyu SXR，绕过常规合成器输出和时间扭曲。其余不符合条件的帧继续走标准路径。direct 路径的双眼 swapchain 至少创建 6 张图像，并在 Qiyu 异步消费期间延迟释放源图像：

```mermaid
flowchart LR
    A[应用提交单层双眼投影] --> B{同一双层 swapchain 图像}
    B -->|是| C[解析左右眼 FOV 与 flip_y]
    C --> D[从 swapchain allocation 获取 AHardwareBuffer]
    D --> E[创建或复用 EGL 图像纹理]
    E --> F[提交 direct projection 与 frame_id]
    F --> G[Qiyu SDK]
    B -->|否| H[回退双眼 swapchain 路径]
```

该路径直接提交应用已渲染的图像，因此不会在应用绘制期间调用 `qiyu_StartEye` / `qiyu_EndEye`；这两个 API 必须包围真实的 eye-buffer 绘制阶段，不能在提交时补调用。图像格式、分辨率或同步条件不满足时，不会修改应用侧 swapchain，并由标准输出路径继续处理。

## 自动发布

GitHub Actions 工作流会在 `qiyu-inprocess-runtime` 分支推送或手动触发时：

1. 检出本仓库与 `hallychou/QiyuNativeSDK`。
2. 安装 Java 17、Android SDK、NDK、CMake 和 `glslangValidator`。
3. 使用仓库 Secrets 解码并加载签名密钥。
4. 构建签名后的 `inProcessRelease` APK。
5. 使用 `apksigner` 和 `aapt` 验证签名及 application ID。
6. 将 APK 上传为 `qiyu-release-isolated-apk` 构件。

工作流需要配置以下 GitHub Actions Secrets：

- `SIGNING_KEY`：Base64 编码的 Android keystore
- `ALIAS`
- `KEY_STORE_PASSWORD`
- `KEY_PASSWORD`

工作流文件：[`.github/workflows/qiyu-release.yml`](.github/workflows/qiyu-release.yml)

## 构建依赖

除 Monado 原有 Android 构建依赖外，建议准备：

- JDK 17
- Android SDK Platform 35
- Android Build Tools 34.0.0
- Android NDK 26.3.11579264
- CMake 3.22.1
- `glslangValidator`
- Eigen（未在本机发现时可由 Gradle 下载）
- 可用的 Qiyu Native SDK

本地构建示例：

```powershell
$env:JAVA_HOME = "C:/path/to/jdk-17"
.\gradlew.bat `
  :src:xrt:targets:openxr_android:assembleInProcessRelease `
  "-PqiyuNativeSdkDir=C:/path/to/QiyuNativeSDK/QiyuNativeSDK" `
  -PqiyuReleaseInstall
```

## 注意事项

- 本分支面向 Qiyu Android 设备，主要验证 ABI 为 `arm64-v8a`。
- Qiyu Native SDK 为外部专有依赖，不随此仓库分发。
- direct projection 提交为实验性选项，默认关闭；它绕过常规合成器输出和时间扭曲，在部分应用/固件组合（包括已测试的 Beat Saber 配置）中会导致转头画面跳动。
- 进程内生命周期和宿主插件加载顺序较为敏感；日志标签可使用 `QiyuRuntimeBootstrap`、`qiyu_bridge` 和 `qiyu_device` 排查。
- 开发期间优先使用 Debug AAR，并保留原始 Android 日志以便定位 EGL/fence、SDK 初始化及设备生命周期问题。

## 已知不足

- **direct projection 兼容性待完善**：该实验路径绕过常规合成器输出及时间扭曲；部分应用/固件组合可能在启动或渲染时崩溃或出现转头抖动。图像格式、双层 swapchain 布局和颜色空间兼容性仍需验证。可通过 `-PqiyuDirectSubmit=true` 或 `-DXRT_BUILD_QIYU_DIRECT_SUBMIT=ON` 显式启用。
- **兼容性主要依赖运行时桩和特例**：已包含 foveation、性能等级、legacy Oculus reference space 等兼容逻辑，但未覆盖所有应用或厂商插件的私有行为。
- **转头时偶发卡顿或短暂掉帧**：部分应用在快速转头时可能出现偶发卡顿，表现为画面短暂停顿或不连续。当前已加入输出槽回收、最新帧提交和 fence 等待逻辑，但根因仍可能涉及应用帧时序、合成器调度、Qiyu SDK 提交延迟或 GPU 驱动，尚未形成稳定复现和根因结论。
- **90 Hz 模式偶发掉帧**：在 90 Hz 刷新率下，偶发帧提交超时、错过显示周期或渲染占用过长时可能出现掉帧，进而表现为转头短暂停顿或画面不连续。当前缺少稳定的帧时序数据，尚无法区分是应用提交延迟、合成器反压、fence 等待、Qiyu Native SDK 调度还是设备固件能力问题。

## 许可与贡献

本仓库继续遵循 Monado 上游的许可证及贡献规范。
修改和新增源文件应保留相应的 SPDX 标识；提交前请按仓库现有格式运行格式化与构建检查。
