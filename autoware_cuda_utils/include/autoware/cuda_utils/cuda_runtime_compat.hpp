// Copyright 2026 The Autoware Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef AUTOWARE__CUDA_UTILS__CUDA_RUNTIME_COMPAT_HPP_
#define AUTOWARE__CUDA_UTILS__CUDA_RUNTIME_COMPAT_HPP_

// Maps the CUDA runtime names used by this package to HIP when building for AMD GPUs.

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime_api.h>

// Types
#define cudaError_t hipError_t
#define cudaStream_t hipStream_t
#define cudaMemPool_t hipMemPool_t
#define cudaMemPoolProps hipMemPoolProps
#define cudaPointerAttributes hipPointerAttribute_t

// Constants
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaMemAllocationTypePinned hipMemAllocationTypePinned
#define cudaMemLocationTypeDevice hipMemLocationTypeDevice
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking

// Errors and devices
#define cudaGetErrorName hipGetErrorName
#define cudaGetErrorString hipGetErrorString
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaPointerGetAttributes hipPointerGetAttributes

// Memory
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemsetAsync hipMemsetAsync
#define cudaHostAlloc hipHostAlloc
#define cudaFreeHost hipHostFree
#define cudaMemPoolCreate hipMemPoolCreate
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMallocFromPoolAsync hipMallocFromPoolAsync
#define cudaFreeAsync hipFreeAsync

// Streams
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamGetFlags hipStreamGetFlags

#else

#include <cuda_runtime.h>

#endif

#endif  // AUTOWARE__CUDA_UTILS__CUDA_RUNTIME_COMPAT_HPP_
