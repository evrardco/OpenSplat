#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>

#define MAX_INIT 0.0
#define WARP_SIZE 64

namespace cg = cooperative_groups;

__inline__ __device__ float warp_reduce_sum(float val, const int tile) {
    for ( int offset = tile / 2; offset > 0; offset /= 2 )
        val += __shfl_down(val, offset);

    return val;
}

__inline__ __device__ float block_reduce_sum(float val, const int tile) {
    // On AMD wave-64, warp_reduce_sum with __shfl_down gives the correct sum
    // to lane 0 of each wave. Callers must use threadIdx.x % WARP_SIZE == 0
    // (not tiled_partition<32>::thread_rank() == 0) to identify the write lane.
    return warp_reduce_sum(val, tile);
}

__inline__ __device__ float warp_reduce_max(float val, const int tile) {
    for (int offset = tile / 2; offset > 0; offset /= 2)
        val = max(val, __shfl_xor(val, offset));
    return val;
}

__inline__ __device__ float block_reduce_max(float val, const int tile) {
    // On AMD wave-64, warp_reduce_max with __shfl_xor broadcasts the correct
    // maximum to ALL lanes in the wave (butterfly reduction). No shared memory
    // needed; the previous multi-warp path had a missing-brace bug that caused
    // only warp-0 threads to compute the correct value.
    return warp_reduce_max(val, tile);
}
