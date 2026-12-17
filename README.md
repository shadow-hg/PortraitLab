# PortraitLab · Windows 原生专业修图与 AI 协同暗房

**PortraitLab** 是一款用 Rust、`eframe`/`egui` 和 `wgpu` 构建的 Windows 桌面修图软件。你可以在本地管理图库、显影 RAW、套用预设、编辑蒙版和批量导出，也可以接入多模态模型辅助修图。

**[下载 Windows x64 便携版](https://github.com/shadow-hg/PortraitLab/releases/latest/download/PortraitLab-Windows-x64.zip)** · [版本说明与 SHA-256 校验值](https://github.com/shadow-hg/PortraitLab/releases/latest)

## 快速开始

1. 在 Windows 10/11 x64 上解压下载的 ZIP，运行 `PortraitLab.exe`。显卡和驱动需支持 DirectX 12 或 Vulkan。
2. 点击「导入文件夹」，选择照片目录。编辑参数保存在本地图库，主照片的配方还会写入原图旁的 `.plab.json` 文件。移动照片时请一起保留。
3. 在「预设」或「调整」中修改照片，完成后导出副本。本地修图无需 API Key。HEIC、HEIF 和 AVIF 解码取决于系统安装的 WIC 编解码器。

**数据与 AI**  图库、缩略图和设置默认保存在 `%LOCALAPPDATA%\PortraitLab\PortraitLab\data`。使用远程 AI 服务时，提示词和用于分析的照片预览等内容可能发送给所选服务商。请先确认照片适合分享。可选的 ONNX Runtime 和模型文件需自行准备，便携版不包含这些文件。

---

## 核心架构

- **原生 GUI 与渲染管线（`native/`）**：
  - `src/gpu.rs`：全链路线性 `Rgba16Float` DX12 多 Pass GPU 显影引擎（OKLab/OKLCH 感知色彩、3×3 相机校准矩阵、RGB 独立曲线、8 色 HSL、三向分级、8 通道黑白混色、多尺度高光/阴影、胶片红晕 Halation、奥顿柔光、12-tap Vogel 圆盘景深虚化、高低频保毛孔磨皮、32 点污点修复、16 层画笔/渐变/径向/亮度/色域/语义景深蒙版与布尔运算、3D LUT 烘焙导出）。
  - `src/image_io.rs`：RAW 全尺寸线性解码（`rawler`，支持 CR3/ARW/NEF/RAF/DNG 等，含 20ms 嵌入式快显预览与高光单通道重建）、Windows 11 WIC 原生 HEIC/HEIF/AVIF 解码、内嵌 ICC 色彩管理（`moxcms`）、EXIF 保留导出、水印、Adobe `.cube` 与 RawTherapee `HaldCLUT (.png/.tif)` 3D LUT 解析。
  - `src/vision.rs`：本地语义/深度图（天空/主体/肤色/景深，支持可选 `ort 2.0` + DirectML ONNX 模型动态接管）、大面积杂物消除（Exemplar + 线性空间调和扩散）、参考图 OKLab/CDF 数学匹配解算、AI 智能选片（Tenengrad 清晰度 + 曝光 + dHash 连拍去重）与光照场景聚类。
  - `src/recipe.rs`：非破坏性参数配方模型、预设强度混合引擎、Lightroom `.xmp` 解析器与 **120 套内置预设**（32 套手调品牌/胶片配方 + 88 套 MIT 开源 Lightroom `.xmp` 预设，见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）。
  - `src/catalog.rs`：本地 SQLite 图库、撤销/重做历史、批次回滚、虚拟副本、`.plab.json` Sidecar 同步、自定义预设库与个人审美档案（TasteProfile）。
  - `src/harness.rs` & `src/llm.rs`：多模态 AI 自主修图闭环（Before/After 视觉审视、3 风格 2×2 赛马提案、参考图三联图对齐、圈选局修、全图库自主调度、Windows DPAPI 密钥加密与 SSRF 防护）。
  - `src/ui/`：ISO-3664 中性灰暗房界面（图库网格 / 2–4 图同步对比视图 / DX12 修图画布；右侧独立「预设」「调整」「AI 助手」三栏检查器；直方图 / 波形图 / 矢量示波器 + 肤色轴 I-Line）。

---

## 构建与测试

构建需要 Windows x64、Rust stable（MSVC 工具链）、Visual Studio C++ 生成工具和 Windows SDK。两项 GPU 测试需要可用的 DirectX 12 或 Vulkan 适配器。

```powershell
# 从仓库根目录进入原生应用目录
Set-Location native
cargo test --release --locked --no-fail-fast

# 构建优化版 Release 单文件可执行程序
cargo build --release --locked
# 产出：native\target\release\PortraitLab.exe
```

## 开源许可与第三方致谢

内嵌开源 Lightroom `.xmp` 预设均遵循 MIT 协议，完整版权声明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
