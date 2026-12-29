# Building a Windows HIP engine for gfx1151 (Strix Halo / Ryzen AI Max+)

This documents a verified build of the HIP engine for AMD **Strix Halo** APUs
(Ryzen AI MAX+ 395 → Radeon 8060S, `gfx1151`, PCI `VEN_1002&DEV_1586`) on
Windows x64, including the one toolchain workaround currently required.

`buildhip.cmd` already generalizes over `HIP_ARCHS`; nothing in the source
needs to change. What is Strix Halo specific is the **SDK track** and a
**compiler workaround**.

## Why the stock recipe does not cover it

- `.github/workflows/hip-build.yml` uses TheRock's
  `therock-dist-windows-gfx110X-all` SDK with `HIP_ARCHS=gfx1036,gfx1100`.
  TheRock's stable repo publishes **no gfx115X Windows tarball**.
- `HSA_OVERRIDE_GFX_VERSION` does not work on Windows, and RDNA 3.5 cannot
  execute gfx1100 code objects.
- gfx1151 **is** officially supported by the HIP SDK for Windows 7.2+ and by
  the ROCm 10.0 pip/AMD-Install-Manager wheels (`rocm_sdk_device_gfx1151`
  ships Tensile/BLAS kernels for it), so the engine builds natively for it.

## Prerequisites

- Visual Studio BuildTools with the MSVC C++ toolset (`vcvars64.bat`).
- CMake, Ninja, git.
- ROCm 10.0.0 components for Windows (AMD Install Manager, or the
  `rocm_sdk_*` wheels it installs into your Python `site-packages`):
  `rocm_sdk_core`, `rocm_sdk_devel`, `rocm_sdk_libraries`,
  `rocm_sdk_device_gfx1151`.

Let `SP` be the `site-packages` directory containing `_rocm_sdk_devel` and
`_rocm_sdk_libraries`.

## Workaround required on VS 2026 (MSVC STL ≥ 14.51)

With clang 23 (ROCm 10.0) + MSVC STL 14.52, every HIP translation unit fails:

```
__clang_cuda_math_forward_declares.h:97:17: error: __device__ function
  'isgreater' cannot overload __host__ __device__ function 'isgreater'
cmath:708:17: note: previous declaration is here
```

The STL's `_CLANG_BUILTIN2` comparison builtins collide with HIP's `__device__`
math declarations because `<cmath>` is included first. Fix (backport of
llvm/llvm-project#201563): in
`%SP%\_rocm_sdk_devel\lib\llvm\lib\clang\23\include\__clang_hip_runtime_wrapper.h`,
include the forward declarations before `<cmath>`:

```c
#if !defined(__HIPCC_RTC__)
#include <__clang_cuda_math_forward_declares.h>   // added
#include <cmath>
#include <cstdlib>
```

## Build

```bat
set "ROCM_PATH=%SP%\_rocm_sdk_devel"
set "HIP_ARCHS=gfx1151"
call "C:\Program Files (x86)\Microsoft Visual Studio\<ver>\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
buildhip.cmd
```

Output: `build-hip\yue-server.exe`, `build-hip\ggml-hip.dll` (native gfx1151
kernels) plus the runtime-dispatched CPU variant DLLs.

## Runtime

`ggml-hip.dll` imports `amdhip64_7.dll` and `hipblas.dll`; rocBLAS needs its
Tensile library folder. Put these on `PATH` (libraries first, then devel), or
copy them next to the exe:

```bat
set "PATH=D:\path\to\build-hip;%SP%\_rocm_sdk_libraries\bin;%SP%\_rocm_sdk_devel\bin;%PATH%"
yue-server.exe --model YuE2-3B-BF16.gguf --vae YuE2-Vae-F32.gguf
```

`_rocm_sdk_libraries\bin` carries `rocblas.dll`, `hipblas.dll` and
`rocblas\library\gfx1151\` (Tensile `.co` kernels); `_rocm_sdk_devel\bin`
carries `amdhip64_7.dll`.

## Verification

Startup log must show the GPU detected natively and the self-test passing:

```
ggml_cuda_init: found 1 ROCm devices (Total VRAM: 110468 MiB):
  Device 0: AMD Radeon(TM) 8060S Graphics, gfx1151 (0x1151), VMM: no, Wave Size: 32
[Load] Self-test on ROCm0: ok
```

## Measured impact (Ryzen AI MAX+ 395, 8060S, Windows x64)

One ~145 s song, same prompt and seed, 32-step midpoint solver, compared
against the Vulkan backend with FP16 clamp that ships with YuE2-Studio:

| Stage | Vulkan | HIP gfx1151 | Δ |
|---|---|---|---|
| AR semantic | 25.8 ms/step | 19.5 ms/step | −24% |
| NAR acoustic | 5.90 s/step | 2.29 s/step | −61% (2.6×) |
| VAE decode | 5.7 s | 4.2 s | −26% |
| Pipeline | 343.9 s (0.4× realtime) | 187.4 s (0.7× realtime) | 1.84× |

## Studio integration

Device recognition in YuE2-Studio (`engine_hip.rs` `gfx_of()` maps only
`DEV_13C0/7448/7449/744A/744C/745E`) rejects `DEV_1586`, so the Studio UI
still falls back to Vulkan on Strix Halo until a `gfx1151` package is
published and the device table is extended. Tracked in
timoncool/YuE2-Studio#819.