#include "preprocess.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                              \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            abort();                                                            \
        }                                                                       \
    } while (0)

// Match Ultralytics LetterBox geometry. Box scaling intentionally does not use
// the half-pixel offset required by image interpolation: scale_boxes() restores
// boxes with (coordinate - integer_padding) / gain.
void AffineMatrix::compute(int img_w, int img_h, int net_w, int net_h)
{
    const double gain = std::min(
        static_cast<double>(net_w) / img_w,
        static_cast<double>(net_h) / img_h);

    // Python round() is ties-to-even. nearbyint() matches it under the default
    // IEEE rounding mode; std::round() would round ties away from zero.
    resize_w = static_cast<int>(std::nearbyint(img_w * gain));
    resize_h = static_cast<int>(std::nearbyint(img_h * gain));
    pad_left = static_cast<int>(std::round((net_w - resize_w) * 0.5 - 0.1));
    pad_top  = static_cast<int>(std::round((net_h - resize_h) * 0.5 - 0.1));

    const float g = static_cast<float>(gain);
    i2d[0] = g;   i2d[1] = 0.f; i2d[2] = static_cast<float>(pad_left);
    i2d[3] = 0.f; i2d[4] = g;   i2d[5] = static_cast<float>(pad_top);

    const float inv = 1.f / g;
    d2i[0] = inv; d2i[1] = 0.f; d2i[2] = -pad_left * inv;
    d2i[3] = 0.f; d2i[4] = inv; d2i[5] = -pad_top  * inv;
}

// Fused LetterBox + BGR-to-RGB + HWC-to-CHW + normalization. The interpolation
// uses OpenCV INTER_LINEAR's 11-bit uint8 coefficient path, including uint8
// rounding before normalization. Ultralytics calls cv2.resize on a uint8 image.
static __global__ void preprocess_kernel(
    const uint8_t* __restrict__ src,
    int src_w, int src_h, int src_stride,
    float* __restrict__ dst,
    int net_w, int net_h,
    int resize_w, int resize_h, int pad_left, int pad_top)
{
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= net_w || dy >= net_h) return;

    constexpr float INV255 = 1.f / 255.f;
    float r = 114.f * INV255;
    float g = r;
    float b = r;

    const int rx = dx - pad_left;
    const int ry = dy - pad_top;
    if (rx >= 0 && rx < resize_w && ry >= 0 && ry < resize_h) {
        const float sx = ((float)rx + 0.5f) * ((float)src_w / resize_w) - 0.5f;
        const float sy = ((float)ry + 0.5f) * ((float)src_h / resize_h) - 0.5f;

        int x0 = (int)floorf(sx);
        int y0 = (int)floorf(sy);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        const float fx = sx - (float)x0;
        const float fy = sy - (float)y0;

        constexpr int COEF_SCALE = 1 << 11;
        const int ax1 = __float2int_rn(fx * COEF_SCALE);
        const int ay1 = __float2int_rn(fy * COEF_SCALE);
        const int ax0 = COEF_SCALE - ax1;
        const int ay0 = COEF_SCALE - ay1;

        x0 = max(0, min(x0, src_w - 1));
        x1 = max(0, min(x1, src_w - 1));
        y0 = max(0, min(y0, src_h - 1));
        y1 = max(0, min(y1, src_h - 1));

        const int off00 = y0 * src_stride + x0 * 3;
        const int off01 = y0 * src_stride + x1 * 3;
        const int off10 = y1 * src_stride + x0 * 3;
        const int off11 = y1 * src_stride + x1 * 3;
        constexpr int ROUND_DELTA = 1 << 21;

#define RESIZE_CHANNEL(c) ((                                                   \
            __ldg(src + off00 + (c)) * ax0 * ay0 +                             \
            __ldg(src + off01 + (c)) * ax1 * ay0 +                             \
            __ldg(src + off10 + (c)) * ax0 * ay1 +                             \
            __ldg(src + off11 + (c)) * ax1 * ay1 + ROUND_DELTA) >> 22)
        const int B = RESIZE_CHANNEL(0);
        const int G = RESIZE_CHANNEL(1);
        const int R = RESIZE_CHANNEL(2);
#undef RESIZE_CHANNEL

        r = (float)R * INV255;
        g = (float)G * INV255;
        b = (float)B * INV255;
    }

    const int area = net_w * net_h;
    const int idx  = dy * net_w + dx;
    dst[idx]            = r;
    dst[idx + area]     = g;
    dst[idx + area * 2] = b;
}

void preprocess_gpu(
    const uint8_t* src_d, int src_w, int src_h,
    float*         dst_d, int net_w, int net_h,
    const float*   d2i_d,
    int            resize_w, int resize_h,
    int            pad_left, int pad_top,
    cudaStream_t   stream)
{
    // d2i_d is uploaded with the image and consumed by postprocessing.
    (void)d2i_d;
    const dim3 block(32, 16);
    const dim3 grid((net_w + block.x - 1) / block.x,
                    (net_h + block.y - 1) / block.y);
    preprocess_kernel<<<grid, block, 0, stream>>>(
        src_d, src_w, src_h, src_w * 3, dst_d, net_w, net_h,
        resize_w, resize_h, pad_left, pad_top);
    CUDA_CHECK(cudaPeekAtLastError());
}
