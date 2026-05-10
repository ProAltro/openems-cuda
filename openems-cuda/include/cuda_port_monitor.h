#pragma once

#include <cuda_runtime.h>
#include <vector>

class Engine_CUDA;

// GPU-native port monitor.
// Computes voltage (line integral of E-field along port direction)
// and current (loop integral of H-field around the port cross-section)
// directly on GPU arrays, accumulating time series in GPU memory.
class CUDAPortMonitor
{
public:
    // port_dir: 0=x, 1=y, 2=z
    // start/stop: integer cell indices (inclusive) for voltage probe
    // curr_start/stop: optional separate geometry for current loop.
    //   If nullptr, current loop is inferred from voltage start (1-cell offset).
    // volt_weight / curr_weight: openEMS probe weights (e.g. volt=-1, curr=+/-1)
    CUDAPortMonitor(Engine_CUDA* eng,
                    const unsigned int start[3],
                    const unsigned int stop[3],
                    unsigned int port_dir,
                    float volt_weight = 1.0f,
                    float curr_weight = 1.0f,
                    const unsigned int curr_start[3] = nullptr,
                    const unsigned int curr_stop[3] = nullptr);
    ~CUDAPortMonitor();

    void Record(unsigned int numTS);

    std::pair<std::vector<float>, std::vector<float>> FetchTimeSeries();

    size_t GetNumSamples() const { return m_num_samples; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

protected:
    Engine_CUDA* m_eng;
    cudaStream_t m_stream;

    unsigned int m_start[3];
    unsigned int m_stop[3];
    unsigned int m_port_dir;
    float        m_volt_weight;
    float        m_curr_weight;

    float* d_volt_ts = nullptr;
    float* d_curr_ts = nullptr;
    size_t m_capacity = 0;
    size_t m_num_samples = 0;

    // Persistent device scratch buffers for async reduction (avoid cudaMalloc in loop)
    float* d_v_sum = nullptr;
    float* d_c_sum = nullptr;

    // Device geometry for voltage (list of cells to sum)
    unsigned int* d_volt_pos = nullptr;
    unsigned int m_n_volt = 0;

    // Device geometry for current (list of H-field edges with signs)
    unsigned int* d_curr_edges = nullptr;  // [5 * n_edges] = {i,j,k,comp,sign}
    unsigned int m_n_curr = 0;

    void GrowBuffers(size_t needed);
    void BuildGeometry(const unsigned int curr_start[3] = nullptr,
                       const unsigned int curr_stop[3] = nullptr);
};
