<p align="center">
  <img src="assets/Silnik-Logo.png" alt="Silnik-16 logo" width="220">
</p>

# Silnik-16 (v1.0.0)

**Open-Source Hybrid HLE/JIT + Soft-RT Runtime & Launcher for Scarlett / Series S builds on Legacy PC Hardware.**

Silnik-16 is a community runtime and launcher that brings three complementary compatibility layers together in one hybrid pipeline: **Westmere**, **AURA** and **VODKA**. It is built for legacy gaming PCs: older processors without AVX2 and graphics cards without hardware DXR can still run supported **Scarlett / Series S** builds through dynamic JIT translation and a software ray-tracing fallback.

> **No game files.** This repository contains only source code, build scripts, replacement shaders, documentation and project assets. It does **not** ship any game files, game assets, saves, caches, executables, keys, firmware or other copyrighted materials. You must supply your own legally obtained copy of the software you want to run.

---

## Highlights

- **3-way hybrid runtime (`Westmere` + `AURA` + `VODKA`)** — HLE, a dynamic JIT translation layer and a high-performance Windows x64 runtime work together in a single pipeline.
- **Dynamic JIT translator for AVX2 / BMI2** — translates hot x86-64 code that uses AVX2, FMA and BMI instructions on CPUs that lack AVX2 (Westmere, Ivy Bridge and similar), instead of requiring a CPU upgrade.
- **Soft-RT fallback layer** — a software ray-tracing path for GPUs without hardware DXR (for example GTX 16xx and Pascal cards). The `-Leve` flag skips the heaviest RT passes for extra FPS on weaker GPUs, and the launcher enables it automatically for GTX 10xx / older cards.
- **VRAM optimization presets** — one-click **4 GB VRAM (Max FPS)**, **6 GB VRAM (Balanced — GTX 1660S)** and **8+ GB VRAM (High)** profiles. Presets change only the relevant keys in `options.ini` and `data/7952987A/settings.ini` and save both files as UTF-8 without BOM. The 4 GB preset uses `960x540`, `frame_rate = 15` and minimal draw scale to avoid CPU slowdown on weak systems.
- **Silnik-16 Launcher (C# WinForms)** — a single-file, dependency-free launcher with hardware auto-detection: CPU and GPU names via WMI, AVX2 support via `IsProcessorFeaturePresent(40)`, JIT status, automatic `-Leve` selection, a neutral dark-blue UI, a `RU / EN` language switch, a procedurally drawn banner, launch flags (`-SeriesS`, `-Leve`, `-Intro`) and one-click folder shortcuts.
- **Portable layout** — the launcher and runtime work from sibling folders relative to the release root; no installer and no registry state are required.

---


## Showcase

![Silnik-16 Launcher UI & Hardware Auto-Detection](assets/showcase-launcher.jpg)

*Silnik-16 v1.0.0 launcher interface running on Intel Xeon E5-2650 v2 (No AVX2) + NVIDIA GTX 1660 Super.*

## Repository layout

| Path | Description |
| --- | --- |
| `crates/` | Rust workspace: HLE, loader, PE/format handling, GPU/shader pipeline, `larp-westmere` JIT layer and supporting crates |
| `apps/larp/` | Runtime application target; the release build produces the runtime executable `target/release/vodka.exe` |
| `launcher/` | Launcher workspace plus the single-file C# WinForms launcher `Silnik16Launcher.cs` |
| `assets/` | Silnik-16 branding: `Silnik-Logo.png`, `Silnik-Symbol.png` and the 64×64 launcher icon `Silnik-Symbol.ico` |
| `shaders/` | Hand-written and replacement HLSL shaders used by the Soft-RT / hybrid pipeline |
| `scripts/` | Build, check and release helper scripts |
| `third-party/` | Bundled third-party source trees (under their own licenses) |
| `linux/`, `.github/` | Linux notes and CI / issue templates |

Build outputs, logs, caches, runtime data, mods, disk images and any local distribution files are ignored by Git (see `.gitignore`). None of those files belong in the repository.

---

## Requirements

- **Windows 10 or 11 x64**.
- **Rust toolchain** matching `rust-toolchain.toml` (channel `1.98.1`, target `x86_64-pc-windows-msvc`, components `rustfmt`, `clippy`). Install it with `rustup`; Cargo fetches the remaining Rust dependencies.
- **.NET Framework 4.x** for the launcher — the built-in `C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe` compiler is sufficient. The launcher uses only `System.Windows.Forms`, `System.Drawing` and `System.Management`; no NuGet packages or third-party libraries are required.
- **Your own legally obtained distribution copy** of the software you want to run (not included in this repository).

---

## Build from source

### 1. Runtime (Rust workspace)

Run from the repository root.

**Bash / MSYS / Git Bash:**

```bash
RUSTFLAGS="-C target-cpu=ivybridge" cargo build --release
```

**PowerShell:**

```powershell
$env:RUSTFLAGS = "-C target-cpu=ivybridge"
cargo build --release
```

The release build produces `target/release/vodka.exe`. In the release layout this binary is deployed as `engine/aura.exe`; the Westmere JIT translation path is compiled in and selected automatically at runtime depending on CPU support.

> The `-C target-cpu=ivybridge` flag is intentional: it keeps the runtime compatible with older CPUs while the Westmere JIT layer handles AVX2/BMI2 code that the host CPU cannot execute natively.

### 2. Launcher (C# WinForms)

Run from the repository root:

```bat
C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /target:winexe /optimize+ /win32icon:assets\Silnik-Symbol.ico /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll /out:launcher\Silnik16.exe launcher\Silnik16Launcher.cs
```

The command compiles `launcher/Silnik16Launcher.cs` into `launcher\Silnik16.exe` with the 64×64 Silnik-16 symbol embedded as the executable icon. The launcher loads the same icon at runtime through `Icon.ExtractAssociatedIcon(Application.ExecutablePath)`.

For a release bundle, place the compiled `Silnik16.exe` into the `launcher/` folder of the distribution next to `engine/`, `bin/`, `data/`, `options.ini` and `game-dir.txt`.

### Release layout expected by the launcher

The launcher and runtime are designed to live in a portable folder like this (runtime files are **not** part of this repository):

```text
<release root>/
├─ engine/aura.exe
├─ launcher/Silnik16.exe
├─ bin/launch-aura.ps1
├─ data/7952987A/settings.ini
├─ cache-aura/
├─ logs/
├─ mods/
├─ options.ini
└─ game-dir.txt
```

The launcher resolves `options.ini`, `data/7952987A/settings.ini`, `game-dir.txt`, `mods/`, `logs/` and `bin/launch-aura.ps1` relative to its own parent folder. Launching starts `powershell.exe -NoProfile -ExecutionPolicy Bypass -File "<release root>\bin\launch-aura.ps1"` with the selected flags and working directory set to the release root.

---

## Launcher overview

| Control | Purpose |
| --- | --- |
| **System Info** | CPU and GPU names, AVX2 status and JIT mode: `Modern CPU (AVX2) -> JIT Auto-Off` or `Legacy CPU (No AVX2) -> JIT Enabled` |
| **Graphics Presets** | `4 GB VRAM (Max FPS)`, `6 GB VRAM (Balanced — GTX 1660S)`, `8+ GB VRAM (High)`; edits only the preset keys and keeps UTF-8 without BOM |
| **`-SeriesS`** | Enables the Series S profile (on by default) |
| **`-Leve`** | Light mode that skips the heaviest Soft-RT passes (auto-enabled for Pascal / GTX 10xx and older GPUs) |
| **`-Intro`** | Shows the opening intro instead of skipping it (off by default) |
| **Game folder** | Path to the local distribution folder, stored in `game-dir.txt` |
| **Open mods folder / Open logs** | Opens `mods/` or `logs/` next to the launcher |
| **Launch Silnik-16** | Starts the runtime via `bin/launch-aura.ps1` with the selected flags |
| **RU / EN** | Switches the launcher interface language |

The launcher icon and window branding come from `assets/Silnik-Symbol.ico` (`/win32icon` + `Icon.ExtractAssociatedIcon`).

---

## Checksums

Release checksums are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt):

```text
<sha256>  engine/aura.exe
<sha256>  launcher/Silnik16.exe
```

Verify a downloaded binary from the release root with:

```powershell
Get-FileHash -Algorithm SHA256 .\engine\aura.exe
Get-FileHash -Algorithm SHA256 .\launcher\Silnik16.exe
```

or, with GNU coreutils / Git Bash:

```bash
sha256sum -c SHA256SUMS.txt
```

The binaries themselves are intentionally ignored by Git and are distributed only as release assets.

---

## Credits & Licenses (GPL v3 + MIT)

Silnik-16 exists thanks to the open-source community and the authors of the original components. We sincerely thank:

- **zro** — original research and foundational components that paved the way for this project.
- **AURA** — runtime integration, the software ray-tracing / fallback stack and runtime workflows behind the AURA hybrid layer.
- **Westmere** — dynamic JIT translation of AVX2 / FMA / BMI instructions for CPUs without AVX2 (Westmere, Ivy Bridge and similar).
- **VODKA** — the high-performance Windows x64 runtime foundation and compatibility layer on which the hybrid pipeline is built.

### Licenses

- **Runtime and Rust workspace** (`crates/`, `apps/`, `shaders/`, `scripts/`, etc.) — **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE) for the full text.
- **Silnik-16 Launcher** (`launcher/Silnik16Launcher.cs`) — **MIT License**. The full MIT license header is included at the top of the source file.
- **Bundled third-party sources** in `third-party/` and external Rust crates — distributed under their own respective licenses; see the corresponding directories and `Cargo.toml` / `Cargo.lock`.

### No game files or copyrighted materials

This repository and its releases do **not** contain any game files, game code, game assets, saves, caches, executables, product keys, firmware or other copyrighted materials. No game files are tracked by Git, and `.gitignore` excludes binaries, disk images, distribution folders and runtime data. All product names, trademarks and registered trademarks are the property of their respective owners. This project is independent and is not affiliated with, sponsored by or endorsed by any game developer, publisher or platform holder.

---

## Русский (кратко)

**Silnik-16 (v1.0.0)** — открытый гибридный рантайм (**HLE/JIT + Soft-RT**) и лаунчер для сборок **Scarlett / Series S** на устаревшем железе ПК.

**Ключевые возможности**

- **Гибрид 3-в-1:** `Westmere` + `AURA` + `VODKA` в одном конвейере.
- **Динамический JIT-транслятор AVX2 / BMI2** для процессоров без AVX2 (Westmere, Ivy Bridge и аналогичные).
- **Soft-RT прослойка** для видеокарт без аппаратного DXR (GTX 16xx, Pascal и другие); флаг `-Leve` отключает самые тяжёлые проходы RT ради FPS и включается автоматически для GTX 10xx и старее.
- **Пресеты оптимизации VRAM:** 4 ГБ (Max FPS: `960x540`, `frame_rate = 15`), 6 ГБ (Balanced — GTX 1660S) и 8+ ГБ (High). Меняются только нужные ключи в `options.ini` и `data/7952987A/settings.ini`; файлы сохраняются в UTF-8 без BOM.
- **Лаунчер Silnik-16 на C# WinForms:** автодетект CPU/GPU через WMI, проверка AVX2 через `IsProcessorFeaturePresent(40)`, статус JIT, авто-выбор `-Leve`, флаги `-SeriesS` / `-Leve` / `-Intro`, выбор папки дистрибутива (`game-dir.txt`), кнопки открытия `mods/` и `logs/`, переключатель языка `RU / EN`, процедурно нарисованный баннер и иконка `assets/Silnik-Symbol.ico`.

**Сборка из исходников**

```bash
RUSTFLAGS="-C target-cpu=ivybridge" cargo build --release
```

Лаунчер (из корня репозитория):

```bat
C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /target:winexe /optimize+ /win32icon:assets\Silnik-Symbol.ico /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll /out:launcher\Silnik16.exe launcher\Silnik16Launcher.cs
```

**Лицензии и благодарности**

- Рантайм и Rust-воркспейс — **GPL v3** (`LICENSE`), лаунчер `launcher/Silnik16Launcher.cs` — **MIT**.
- Огромная благодарность авторам оригинальных компонентов: **zro**, **AURA**, **Westmere**, **VODKA**.
- В репозитории **нет игровых файлов и копирайт-материалов**: только исходный код, скрипты сборки, шейдеры, документация и ассеты проекта. Для запуска нужна собственная легальная копия дистрибутива.
