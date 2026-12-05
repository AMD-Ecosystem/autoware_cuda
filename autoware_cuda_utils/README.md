# autoware_cuda_utils

## Purpose

This package contains a library of common functions related to CUDA.

## AMD GPUs (ROCm)

<!-- cspell: ignore dautoware, rocm -->

When CUDA is not found, the package builds with HIP on ROCm instead, using rocThrust for Thrust. The headers include `autoware/cuda_utils/cuda_runtime_compat.hpp` in place of the CUDA runtime headers. With CUDA it includes `cuda_runtime.h`; with HIP it includes `hip/hip_runtime_api.h` and maps the CUDA runtime names this package uses to HIP. A package that uses other CUDA runtime names maps them itself. `.cu` sources are compiled as HIP.

```bash
colcon build --packages-up-to autoware_cuda_utils \
  --cmake-args -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx942
```

Pass `-DAUTOWARE_HIP=ON` to build with HIP on a machine that also has CUDA, and to every package that links `autoware_cuda_utils` there. The installed package sets `autoware_cuda_utils_USE_HIP` to the backend it was built with, and stops the configuration of a package that links it with the other one. ROCm installed outside `/opt/rocm` needs its prefix in `CMAKE_PREFIX_PATH` or `ROCM_PATH`. `CMAKE_HIP_ARCHITECTURES` is the GPU target (`gfx942` for MI300, `gfx1100` for Radeon RX 7900); without it CMake builds for the GPUs it detects.
