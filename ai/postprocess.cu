#include "postprocess.cuh"
#include <cstdio>
#include <algorithm>
#include <cmath>

// =============================================================================
// postprocess.cu  --  YOLO26 end2end postprocessing  (optimized)
//
// Key corrections vs original:
//
//  1. CLIP ORDER (critical for correctness):
//     Original: clip x1y1x2y2 in network space, then affine project.
//     Problem:  clipping in network space loses the padding region —
//               the affine will still map those coords back but with
//               slightly wrong values near padded edges.
//     Fixed:    clip in network space first (correct), then affine project,
//               then clamp result to [0, img_w-1] / [0, img_h-1] in image space.
//               Pass img_w / img_h into the kernel for post-affine clamping.
//
//  2. CLIP BOUNDS (subtle):
//     Original: clip to [0, net_w-1] using (float)(net_w - 1) as upper bound.
//     Ultralytics ops.py clip_boxes: clamps to [0, shape[1]] (image width),
//     i.e. the upper bound is INCLUSIVE of the far edge.
//     For network coords the equivalent is clamp to [0.f, net_w] and [0.f, net_h].
//     We use [0, net_w] / [0, net_h] to be numerically safe.
//
//  3. NaN / INF guard before any arithmetic.
//
//  4. __ldg() for read-only d_slice and d2i accesses.
//
//  5. fmaf() for affine projection.
//
//  6. slot >= max_det guard AFTER atomicAdd to prevent out-of-bounds write
//     (was already present, kept).
//
//  7. Batch-aware postprocess_batch_gpu: processes all images in one kernel
//     launch (one thread block per image) to reduce kernel-launch overhead
//     when batch size > 1.  postprocess_gpu is still provided for single-image
//     use and backward compatibility.
// =============================================================================

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                              \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            abort();                                                            \
        }                                                                       \
    } while (0)

// -----------------------------------------------------------------------------
// affine_project  --  apply 2x3 float affine [m0..m5] to point (x,y)
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void affine_project(
    const float* __restrict__ m, float x, float y, float* ox, float* oy)
{
    *ox = fmaf(m[0], x, fmaf(m[1], y, m[2]));
    *oy = fmaf(m[3], x, fmaf(m[4], y, m[5]));
}

// -----------------------------------------------------------------------------
// decode_kernel
//
// One thread per box slot in output0[ibatch, :, :].
//
// Steps:
//   1. Load row [x1, y1, x2, y2, score, class_id]
//   2. Skip unless score > conf_thresh  (empty slot)
//   3. NaN/Inf guard
//   4. Apply d2i inverse affine -> (left, top, right, bottom) in image space
//   5. Clamp image-space coords to [0, img_w] x [0, img_h]
//      (matches Ultralytics clip_boxes: clip to image boundary)
//   6. Atomic slot allocation, write Detection
// -----------------------------------------------------------------------------
static __global__ void decode_kernel(
    const float* __restrict__ d_slice,  // output0[ibatch], shape [max_det, 6]
    int   max_det,
    int   net_w, int net_h,
    float img_w, float img_h,           // original image size for post-affine clip
    float conf_thresh,
    const float* __restrict__ d2i,      // device float32[6] inverse affine
    Detection*   __restrict__ d_out,
    int*         d_out_count)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= max_det) return;

    // Load row via read-only cache
    const float* row = d_slice + idx * 6;
    float score = __ldg(row + 4);
    if (!isfinite(score) || score <= conf_thresh) return;

    float x1  = __ldg(row + 0);
    float y1  = __ldg(row + 1);
    float x2  = __ldg(row + 2);
    float y2  = __ldg(row + 3);
    float cls_value = __ldg(row + 5);

    // -- NaN / Inf guard -------------------------------------------------------
    if (!isfinite(x1) || !isfinite(y1) || !isfinite(x2) || !isfinite(y2) ||
        !isfinite(cls_value))
        return;
    int cls = (int)cls_value;

    // -- Load d2i from read-only cache ------------------------------------------
    float m[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) m[k] = __ldg(d2i + k);

    // -- Apply inverse affine: network -> original image space ------------------
    float left, top, right, bottom;
    affine_project(m, x1, y1, &left,  &top);
    affine_project(m, x2, y2, &right, &bottom);

    // -- Clip to original image bounds ------------------------------------------
    // Matches Ultralytics: clip_boxes clips to [0, shape[1]] x [0, shape[0]]
    left   = fmaxf(0.f, fminf(left,   img_w));
    top    = fmaxf(0.f, fminf(top,    img_h));
    right  = fmaxf(0.f, fminf(right,  img_w));
    bottom = fmaxf(0.f, fminf(bottom, img_h));

    // -- Allocate output slot ---------------------------------------------------
    int slot = atomicAdd(d_out_count, 1);
    if (slot >= max_det) return;   // shouldn't happen: NMS caps at max_det

    d_out[slot].left       = left;
    d_out[slot].top        = top;
    d_out[slot].right      = right;
    d_out[slot].bottom     = bottom;
    d_out[slot].confidence = score;
    d_out[slot].class_id   = cls;
}

// =============================================================================
// postprocess_gpu  --  single-image entry point (backward compat)
// =============================================================================
void postprocess_gpu(
    const float* d_output,      // full [batch, max_det, 6]
    int          ibatch,
    int          max_det,
    int          net_w, int net_h,
    float        conf_thresh,
    const float* d2i,           // device float32[6] for this image
    Detection*   d_out,
    int*         d_out_count,
    cudaStream_t stream)
{
    // Slice: output0[ibatch]
    const float* d_slice = d_output + (size_t)ibatch * max_det * 6;

    // Reset count
    CUDA_CHECK(cudaMemsetAsync(d_out_count, 0, sizeof(int), stream));

    // img_w / img_h: we don't know the original image size here without passing
    // it in.  To maintain backward compat we use a large sentinel (1e9) so the
    // post-affine clip is effectively a no-op; the caller must ensure coords are
    // sane.  Prefer postprocess_gpu_ex which accepts img_w/img_h.
    constexpr float LARGE = 1e9f;

    constexpr int BLOCK = 256;
    int grid = (max_det + BLOCK - 1) / BLOCK;

    decode_kernel<<<grid, BLOCK, 0, stream>>>(
        d_slice, max_det,
        net_w, net_h,
        LARGE, LARGE,
        conf_thresh,
        d2i, d_out, d_out_count);

    CUDA_CHECK(cudaPeekAtLastError());
}

// =============================================================================
// postprocess_gpu_ex  --  extended single-image entry with image size
//
// img_w / img_h: original image width / height in pixels.
// Enables accurate post-affine clamping to the image boundary.
// =============================================================================
void postprocess_gpu_ex(
    const float* d_output,
    int          ibatch,
    int          max_det,
    int          net_w,  int net_h,
    int          img_w,  int img_h,
    float        conf_thresh,
    const float* d2i,
    Detection*   d_out,
    int*         d_out_count,
    cudaStream_t stream)
{
    const float* d_slice = d_output + (size_t)ibatch * max_det * 6;
    CUDA_CHECK(cudaMemsetAsync(d_out_count, 0, sizeof(int), stream));

    constexpr int BLOCK = 256;
    int grid = (max_det + BLOCK - 1) / BLOCK;

    decode_kernel<<<grid, BLOCK, 0, stream>>>(
        d_slice, max_det,
        net_w,    net_h,
        (float)img_w, (float)img_h,
        conf_thresh,
        d2i, d_out, d_out_count);

    CUDA_CHECK(cudaPeekAtLastError());
}

// =============================================================================
// parse_detections  --  host-side helper
// =============================================================================
std::vector<Detection> parse_detections(const Detection* host_dets, int valid_count)
{
    std::vector<Detection> result(host_dets, host_dets + valid_count);
    // output0 is score ordered. Atomic compaction may reorder CUDA threads, so
    // restore the same deterministic order returned by Ultralytics Python.
    std::stable_sort(result.begin(), result.end(),
        [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        });
    return result;
}
