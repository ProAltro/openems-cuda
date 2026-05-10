#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

#include "tools/arraylib/array_nijk.h"   // ArrayLib::ArrayNIJK

// Mirrors ArrayLib::ArrayNIJK<T> memory layout on the device.
// N-I-J-K ordering: component is the outer stride, Z is innermost —
// threads iterating over consecutive k values get coalesced loads.
//
// Host methods use cudaMemcpyAsync on the given stream (default: 0).
// Device operator() is callable only inside __device__ / __global__ code.
template <typename T>
class CudaArray
{
public:
    CudaArray() = default;
    ~CudaArray() { free(); }

    // Non-copyable (device memory ownership is exclusive)
    CudaArray(const CudaArray&) = delete;
    CudaArray& operator=(const CudaArray&) = delete;

    // Allocate device memory for N components of an [Nx x Ny x Nz] grid.
    __host__ void alloc(uint32_t N, uint32_t Nx, uint32_t Ny, uint32_t Nz)
    {
        free();
        m_N = N; m_Nx = Nx; m_Ny = Ny; m_Nz = Nz;
        m_size = (size_t)N * Nx * Ny * Nz;
        cudaMalloc(&m_ptr, m_size * sizeof(T));
        cudaMemset(m_ptr, 0, m_size * sizeof(T));
    }

    __host__ void free()
    {
        if (m_ptr) { cudaFree(m_ptr); m_ptr = nullptr; }
        m_size = 0;
    }

    // Upload from a host ArrayNIJK (same layout, direct cudaMemcpyAsync).
    __host__ void upload(const ArrayLib::ArrayNIJK<T>& src, cudaStream_t s = 0)
    {
        cudaMemcpyAsync(m_ptr, src.data(), m_size * sizeof(T),
                        cudaMemcpyHostToDevice, s);
    }

    // Download to a host ArrayNIJK.
    __host__ void download(ArrayLib::ArrayNIJK<T>& dst, cudaStream_t s = 0) const
    {
        cudaMemcpyAsync(dst.data(), m_ptr, m_size * sizeof(T),
                        cudaMemcpyDeviceToHost, s);
    }

    // Upload from a raw host pointer (same N-I-J-K layout, m_size elements).
    __host__ void upload_raw(const T* h_ptr, size_t n_elems, cudaStream_t s = 0)
    {
        cudaMemcpyAsync(m_ptr, h_ptr, n_elems * sizeof(T),
                        cudaMemcpyHostToDevice, s);
    }

    // Upload a single element at flat index (synchronous, for sparse writes).
    __host__ void set_element(size_t flat_idx, T value)
    {
        cudaMemcpy(m_ptr + flat_idx, &value, sizeof(T), cudaMemcpyHostToDevice);
    }

    __host__ T* data() const { return m_ptr; }
    __host__ size_t size() const { return m_size; }

    // Flat linear index matching ArrayNIJK N-I-J-K strides.
    __host__ __device__
    size_t idx(uint32_t n, uint32_t i, uint32_t j, uint32_t k) const
    {
        return (size_t)n * m_Nx * m_Ny * m_Nz
             + (size_t)i * m_Ny * m_Nz
             + (size_t)j * m_Nz
             + (size_t)k;
    }

    __device__
    T& operator()(uint32_t n, uint32_t i, uint32_t j, uint32_t k)
    {
        return m_ptr[idx(n, i, j, k)];
    }

    __device__
    const T& operator()(uint32_t n, uint32_t i, uint32_t j, uint32_t k) const
    {
        return m_ptr[idx(n, i, j, k)];
    }

    uint32_t N()  const { return m_N;  }
    uint32_t Nx() const { return m_Nx; }
    uint32_t Ny() const { return m_Ny; }
    uint32_t Nz() const { return m_Nz; }

private:
    T*       m_ptr  = nullptr;
    size_t   m_size = 0;
    uint32_t m_N = 0, m_Nx = 0, m_Ny = 0, m_Nz = 0;
};
