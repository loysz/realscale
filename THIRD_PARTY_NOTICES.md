# Third-Party Notices & Attributions

RealScale incorporates, invokes, or links against the following open-source projects and community resources. All trademarks and copyrights belong to their respective owners.

---

## 1. xinntao/Real-ESRGAN-ncnn-vulkan
- **Repository:** https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan
- **Copyright:** Copyright (c) 2021 Xintao Wang
- **License:** MIT License
- **Usage in RealScale:** Invoked as an external Vulkan inference runner (`realesrgan-ncnn-vulkan`) in `realscale-core` (`NcnnVulkanBackend`), and optionally fetched by `scripts/setup-ncnn.ps1`.

---

## 2. Tencent/ncnn
- **Repository:** https://github.com/Tencent/ncnn
- **Copyright:** Copyright (C) 2017 THL A29 Limited, a Tencent company. All rights reserved.
- **License:** BSD 3-Clause License
- **Usage in RealScale:** Underlying high-performance neural network inference runtime bundled inside `realesrgan-ncnn-vulkan`.

---

## 3. pykeio/ort
- **Repository:** https://github.com/pykeio/ort
- **Copyright:** Copyright (c) pyke.io / `ort` contributors
- **License:** Dual-licensed under MIT License or Apache License, Version 2.0
- **Usage in RealScale:** Rust bindings for ONNX Runtime used behind the optional `onnx` Cargo feature (`OnnxBackend`), supporting CUDA, DirectML, and CPU execution providers via dynamic loading (`load-dynamic`).

---

## 4. Cykooz/fast_image_resize
- **Repository:** https://github.com/Cykooz/fast_image_resize
- **Copyright:** Copyright (c) Kirill Kuzminykh (Cykooz)
- **License:** Dual-licensed under MIT License or Apache License, Version 2.0
- **Usage in RealScale:** SIMD-accelerated (AVX2/SSE/NEON) and Rayon-parallelized linear-sRGB Lanczos3 and Mitchell image resizing in `realscale-core`.

---

## 5. emilk/egui & eframe
- **Repository:** https://github.com/emilk/egui
- **Copyright:** Copyright (c) Emil Ernerfeldt
- **License:** Dual-licensed under MIT License or Apache License, Version 2.0
- **Usage in RealScale:** Immediate-mode native GUI framework and window/GPU renderer (`eframe` / `egui`) powering `realscale-gui`.

---

## 6. Community Super-Resolution Models (OpenModelDB & upscayl/custom-models)
- **Resources:**
  - OpenModelDB: https://openmodeldb.info/
  - upscayl/custom-models: https://github.com/upscayl/custom-models
- **Attribution:** Community-trained NCNN and ONNX super-resolution models (such as `4xNomos8kSC`, `4x_NMKD-Superscale-SP_178000_G`, and `4xLSDIRCompactC3`) are created and shared by independent model researchers and contributors. Each model remains subject to the license specified by its respective author on OpenModelDB or its upstream repository; users are responsible for reviewing individual model licenses before commercial or redistribution use.

---

## 7. Additional Rust Crate Ecosystem Dependencies
RealScale also builds upon standard Rust crates including `image`, `img-parts`, `rayon`, `clap`, `indicatif`, `crossbeam-channel`, `rfd`, `directories`, `serde`, `toml`, `thiserror`, `anyhow`, `tempfile`, `walkdir`, and `which`, each governed by its respective MIT, Apache-2.0, or BSD license in `Cargo.lock`.
