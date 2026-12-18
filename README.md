# RealScale

A lightweight, high-performance, photography-grade image upscaler written in Rust (**CLI + native `egui` desktop GUI**). Built to deliver crisp, natural enlargements **without** the waxy, plastic, over-smoothed "AI slop" look.

---

## Why "Anti-AI Slop"?

Neural super-resolution networks excel at hallucinating plausible edges, but running them at 100% strength often erases subtle skin pores, foliage texture, film grain, and natural tonal transitions—replacing them with airbrushed, synthetic surfaces.

RealScale solves this with a deterministic, linear-light post-processing pipeline:

1. **Linear-Space SIMD Classic Upscale (`fast_image_resize`):** Maps the original sRGB image into 16-bit linear light and performs SIMD-accelerated (AVX2/SSE + Rayon) Lanczos3 or Mitchell resampling to match the target resolution without gamma-space dark halos.
2. **Realism Blend (Default: 75% AI / 25% Lanczos3):** Blends the AI output with the linear Lanczos3 reference in linear RGB space, recovering authentic micro-texture and preventing plastic skin/foliage.
3. **Optional Target Outscale (Supersampling):** Run a 4x model and cleanly downscale to 2x (or a custom scale) using linear-space Lanczos3 to crush hallucinated artifacts while retaining sharp real detail.
4. **Luminance-Weighted Monochrome Film Grain (Default: 1.5%):** Deterministic silver-halide-style monochrome grain tapered in shadows and highlights to restore organic texture on flat gradients (skies, studio backdrops, skin).
5. **Optional Micro-Contrast (Unsharp Mask):** Gentle thresholded sharpening applied after blending.
6. **ICC & EXIF Metadata Preservation:** Preserves source ICC color profiles and EXIF metadata across PNG, JPEG, WebP, and supports 16-bit lossless TIFF export.

---

## Workspace Architecture

- `crates/realscale-core`: Hot-swappable `UpscaleBackend` trait, model discovery scanner, `NcnnVulkanBackend` (`realesrgan-ncnn-vulkan`), optional `OnnxBackend` (`--features onnx` via `ort` v2 with tiled inference & feathered overlap), Anti-AI-Slop linear pipeline, and ICC/EXIF metadata handling.
- `crates/realscale-cli`: Fast `clap`-based CLI (`realscale-cli`) with `list-models`, single-image and recursive batch processing, progress bars, and timing benchmarks.
- `crates/realscale-gui`: Native darkroom-inspired desktop GUI (`realscale-gui`) built with `eframe`/`egui` featuring drag-and-drop batch queuing, an interactive Before/After split-screen viewer with synchronized pan/zoom (`100%`/`200%`/`400%` + Hold Spacebar for Original), and **instant RAM-cached live preview** when adjusting Realism Blend, Grain, or Unsharp Mask.

---

## Quick Start

### Option A: Download Ready-to-Run Windows `.exe` (Zero Setup)

1. Go to [**Releases**](https://github.com/loysz/realscale/releases/latest) and download **`RealScale-v0.1.1-windows-x86_64-portable.zip`**.
2. Extract the zip file anywhere (e.g., `Desktop\RealScale`).
3. Double-click **`realscale.exe`** — the NCNN Vulkan engine and 3 natural-photo models are already bundled inside!

### Option B: Build Portable Bundle from Source (`dist/RealScale/`)

Clone the repository, build the release binaries, and bundle `realscale.exe` (GUI), `realscale-cli.exe` (CLI), `realesrgan-ncnn-vulkan.exe`, and the 3 recommended natural-photo NCNN models automatically:

```powershell
git clone https://github.com/loysz/realscale.git
cd realscale
cargo build --release --workspace
powershell -ExecutionPolicy Bypass -File .\scripts\bundle-portable.ps1
```

Then open `dist/RealScale/` and double-click `realscale.exe` — zero manual setup required.

### Option C: Manual / Cross-Platform Setup

Run the helper script on Windows to download `realesrgan-ncnn-vulkan` v0.2.0 into `./bin/` and create `./models/`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup-ncnn.ps1
```

On Linux/macOS, place the `realesrgan-ncnn-vulkan` binary in `./bin/` (or on your `PATH`) and place `.param`/`.bin` model pairs in `./models/`.

### Recommended Non-Slop Community Models

Drop matching `.param` + `.bin` pairs (for NCNN) or `.onnx` files (for `--features onnx`) into `./models/`:

- **`4xNomos8kSC`** — Exceptional natural photography and texture retention without waxy smoothing.
- **`4x_NMKD-Superscale-SP_178000_G`** — Balanced photographic detail and clean edges.
- **`4xLSDIRCompactC3`** — Fast, lightweight, sharp natural upscaling with minimal hallucination.

You can browse and download community-trained models at [OpenModelDB](https://openmodeldb.info/) and [upscayl/custom-models](https://github.com/upscayl/custom-models).

---

## Building & Running

### Default Build (NCNN Vulkan Backend)

```powershell
# Run CLI
cargo run --release -p realscale-cli -- list-models
cargo run --release -p realscale-cli -- photo.jpg -m 4xNomos8kSC --blend 75 --grain 1.5 -o photo_2x.png --outscale 2.0

# Run Native Desktop GUI
cargo run --release -p realscale-gui
```

### Optional Native ONNX Runtime Build (`--features onnx`)

Uses `pykeio/ort` v2 with dynamic library loading (`load-dynamic`) and supports CUDA, DirectML (Windows GPU), and CPU execution providers with tiled inference and feathered overlap blending:

```powershell
cargo build --release --workspace --features onnx
```

At runtime, ensure `onnxruntime.dll` (Windows), `libonnxruntime.so` (Linux), or `libonnxruntime.dylib` (macOS) with your desired execution provider (DirectML/CUDA/CPU) is next to the executable or referenced via `ORT_DYLIB_PATH`:

```powershell
$env:ORT_DYLIB_PATH = "C:\path\to\onnxruntime.dll"
cargo run --release -p realscale-cli --features onnx -- photo.png --backend onnx --onnx-provider directml -m 4x_SPAN.onnx
```

---

## Built-In Presets (GUI 1-Click & CLI `--preset`)

| Preset | Realism Blend | Film Grain | Sharpen | Filter | Best For |
| --- | --- | --- | --- | --- | --- |
| **Natural Photo** (`natural-photo`) | 75% AI | 1.5% | 0% | Lanczos3 | Everyday natural photography |
| **Soft Portrait** (`soft-portrait`) | 60% AI | 2.2% | 0% | Mitchell | Skin pores & analog film texture |
| **Crisp Detail** (`crisp-detail`) | 85% AI | 0.8% | 20% | Lanczos3 | Architecture, products & landscapes |
| **Clean AI** (`clean-ai`) | 100% AI | 0.0% | 0% | Lanczos3 | Artwork, compressed sources & A/B compare |

---

## CLI Usage Examples

```powershell
# List discovered models and check backend status
realscale-cli list-models

# Single image using a built-in preset
realscale-cli portrait.jpg -m 4xNomos8kSC --preset soft-portrait --outscale 2.0 -f jpeg --quality 95

# Recursive batch directory upscale to 16-bit lossless TIFF
realscale-cli ./raw_exports -r -m 4xLSDIRCompactC3 --blend 80 --grain 1.0 -f tiff -o ./upscaled_tiff

# Dry-run preview of resolved files and parameters
realscale-cli ./photos -r -m 4xNomos8kSC --dry-run
```

---

## GUI Shortcuts

- **Mouse Wheel:** Zoom centered on cursor (`10%` – `1600%`)
- **Drag Canvas / Drag Divider:** Pan image or slide Before/After split line
- **Double-Click Canvas:** Reset zoom to Fit
- **Hold Spacebar:** Temporarily view 100% Original un-upscaled image
- **Drag & Drop:** Drop single images, multiple files, or folders directly into the window

---

## Credits & Acknowledgements

RealScale stands on the shoulders of remarkable open-source projects and community researchers:

- **[xinntao/Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan)** (MIT) — Vulkan inference runner powering Phase 1 NCNN upscaling.
- **[Tencent/ncnn](https://github.com/Tencent/ncnn)** (BSD-3-Clause) — High-performance neural network inference framework optimized for Vulkan/CPU.
- **[pykeio/ort](https://github.com/pykeio/ort)** (MIT / Apache-2.0) — Safe Rust bindings for ONNX Runtime powering Phase 2 CUDA/DirectML/CPU tiled inference.
- **[Cykooz/fast_image_resize](https://github.com/Cykooz/fast_image_resize)** (MIT / Apache-2.0) — SIMD + Rayon linear-space image resampling for Lanczos3/Mitchell blending and supersampling.
- **[emilk/egui & eframe](https://github.com/emilk/egui)** (MIT / Apache-2.0) — Immediate-mode native Rust GUI framework.
- **Community Model Creators** via **[OpenModelDB](https://openmodeldb.info/)** and **[upscayl/custom-models](https://github.com/upscayl/custom-models)** (including Nomos8k, NMKD Superscale, and LSDIR model authors).

---

## Contributing

Contributions, bug reports, and new backend/pipeline improvements are welcome! Before opening a Pull Request, please verify:

```powershell
cargo test --workspace
cargo test --workspace --features onnx
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features onnx -- -D warnings
```

---

## License

Licensed under the **MIT License**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
