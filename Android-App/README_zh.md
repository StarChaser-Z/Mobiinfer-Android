# MobiInfer · Android App

[English](README.md) | **中文**

**MobiInfer-Android** 自带的端侧 **Android** App。可**完全本地**在高通 **Hexagon NPU（HTP）** 上运行大型多模态模型——无服务器，数据不出设备。

> 部署与安装见仓库根目录的 **[部署指南 / DEPLOY.md](../DEPLOY.md)**；引擎能力与架构见 **[README](../README.md)**。

---

## 当前能力

| 能力 | 状态 |
| --- | --- |
| 完全端侧推理 | ✅ 无远程服务器，全部在手机上运行 |
| **高通 Hexagon NPU（HTP）**加速 | ✅ 语言模型 **和** 视觉编码器都跑在 NPU |
| **MiniCPM-V 4.7 35B-A3B**（MoE）端侧运行 | ✅ 路由专家按需从闪存流式加载（LES） |
| **DSpark** 投机采样 | ✅ Q8_0 草稿，默认最多 3 个草稿 token（默认启用） |
| 多模态输入 | ✅ 文本对话 + 图片问答 |
| App 内 **模型管理** | ✅ 从 ModelScope 下载整包并按 `SHA256SUMS` 校验 |
| Qwen3-VL-4B（HTP） | ✅ 作为第二个模型提供 |

> 部分视觉算子（如位置编码插值 `UPSCALE`）由 CPU 处理。高通路径已在 Hexagon **v79** 上验证，v73+ 可构建但尚未验证。

## 天玑 9400 NPU（实验性）

在 MT6991 设备上开启 **模型管理 → 天玑 9400 NPU（实验性）** 后，列表中会同时显示标准 GGUF 和带有 **MoE · MDLA** 标记的分块模型。该开关与 **NPU 逐 token 解码** 均默认关闭，重新加载模型后生效。

主开关允许 MDLA 以 FP16 执行提示词中的部分矩阵乘。另开逐 token 解码后，生成阶段的稠密层和路由专家也可使用 MDLA。驱动拒绝单行矩阵时会尝试补零到 32 行，仍不支持的运算由 CPU 重算。数据转换和补零可能降低速度，FP16 可能影响输出。

支持尝试加载完整的 `hexagon-tiled-v1` 和 `hexagon-tiled-q3k-compact-v1` 专家包。CPU 按路由读取并还原专家，共用 64 个可写槽位，无需保存第二份模型。采样、视觉编码和路由由 CPU 执行，不启用高通 DSP 或投机解码。系统未开放 Neuron MDLA 时，分块包使用 CPU，标准 GGUF 沿用 Vulkan 或 CPU。

生成结束后，模型管理页顶部显示本次加载以来的累计值。`MDLA` 统计完整交给 NPU 执行的矩阵乘节点，`decode` 统计至少有一个节点在 NPU 上完成的解码步数，`CPU fallback` 统计 NPU 尝试失败后由 CPU 重算的节点。解码开关关闭时不显示 `decode`。

## 支持的模型

本 NPU 分支在 **模型管理** 中提供两个条目（上游 demo 的其它变体已刻意不在此提供）：

| 模型 | 量化 | 体积 | 说明 |
| --- | --- | --- | --- |
| **MiniCPM-V 4.7 35B-A3B** | Q3（混合，tiled 专家） | **~17 GB** | 主线目标。MoE 专家从闪存流式加载；需 Hexagon v79 + ≥12 GB 内存 |
| **Qwen3-VL-4B-Instruct** | Q4_K_M | ~3.3 GB | 视觉语言模型；语言 + 视觉均在 HTP |

4.7 整包**不是单个 GGUF**，而是常驻主模型 + padding 过的 F16 `mmproj` + Q8_0 DSpark 草稿 + 40 层 tiled 专家文件：

```text
files/models/minicpm-v-4_7/
├── minicpm47-les-hexagon.gguf                     # 主模型（不含路由专家）
├── mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf     # 视觉编码器（F16）
├── dspark-MiniCPM-V-4_7-q8_0.gguf                 # DSpark 草稿（Q8_0，必需）
└── experts-htp-tiled/
    ├── manifest.json
    └── layer_000.bin ... layer_039.bin
```

主模型与 `experts-htp-tiled/` 必须来自同一整包；不匹配或专家文件缺失会导致加载失败。

## 环境要求

- 高通骁龙设备，**Hexagon v79** NPU
- Android 8.0 (API 26)+，**arm64-v8a**
- **≥ 12 GB 内存**（4.7 35B-A3B 已验证于 12 GB 设备）
- **≥ 17 GB 可用快速（UFS）存储**——专家按需从闪存读取
- 首次下载约 17 GB 模型建议 Wi‑Fi

## 安装与运行

预编译 APK 发布在父仓库的 [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)。安装后，在 App 内 **模型管理** 下载模型，即可开始对话。

完整步骤（含手动侧载、命令行运行、性能数据、故障排查）见 **[../DEPLOY.md](../DEPLOY.md)**。

## 从源码构建

依赖：Android Studio（Giraffe+）、Android SDK + NDK `27.0.12077973`、CMake `4.1.2`（SDK）、Python 3、Hexagon SDK（`HEXAGON_SDK_ROOT` / `HEXAGON_TOOLS_ROOT`）。

启用文生图构建前，请先初始化图像引擎子模块及其锁定的内层 `ggml`：

```bash
git submodule sync -- third_party/stable-diffusion.cpp
git submodule update --init --checkout -- third_party/stable-diffusion.cpp
git -C third_party/stable-diffusion.cpp submodule sync -- ggml
git -C third_party/stable-diffusion.cpp submodule update --init --checkout -- ggml

# 在 Android-App/MobiInfer-Android 下
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk/6.7.0.0
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

聊天 / MoE 推理引擎位于父仓库根目录，通过相对路径（`-DLLAMA_SRC`）直接引用。只有图像引擎（`third_party/stable-diffusion.cpp` 及其内层 `ggml`）使用 git 子模块；构建时 `tools/imagegen/prepare-sdcpp` 会将 `patches/sdcpp/` 重放到 `app/build/imagegen-source/` 下的独立副本，不改动子模块工作树。仅调试聊天 / MoE 时可传 `-PskipImageGen=1` 跳过图像引擎编译。

- Application ID / 包名：**`com.mobiinfer.demo`**
- 原生库：`libmobiinfer.so`（聊天/MoE 宿主驱动 + `libggml-htp-v*.so` DSP skel；可用 `-PhtpSkels=v79` 选择版本）及 `libimagegen.so` + `libstable-diffusion.so`（`libggml-htp-img-v73/v75/v79/v81/v85.so` DSP skel）

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| 路径 | 内容 |
| --- | --- |
| `MobiInfer-Android/` | Android 客户端（Kotlin + NDK） |
| `../`（仓库根目录） | 共享推理引擎（客户端通过 `-DLLAMA_SRC` 构建） |
| `docs/` | App 级基准数据 |
| `assets/` | 基准测试素材 |
