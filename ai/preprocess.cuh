#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// =============================================================================
// preprocess.cuh  --  YOLO26 / YOLOv8 GPU preprocessing
//
// Pipeline (100% aligned with Ultralytics letterbox):
//   BGR uint8 HWC
//     -> letterbox (scale=min(nw/iw, nh/ih), pad=114, pixel-center aligned)
//     -> BGR -> RGB swap
//     -> /255 float32
//     -> CHW planar
//
// Key alignment points vs Ultralytics Python letterbox:
//   scale = min(net_w / img_w, net_h / img_h)
//   resized width/height use Python round-to-even
//   padding uses round(dw/dh +/- 0.1), with integer left/top placement
//   resize coordinates use OpenCV's half-pixel convention
//   resized values are rounded to uint8 before conversion to float32 and /255
// =============================================================================

struct AffineMatrix {
    float i2d[6];   // image -> network boxes: x * gain + integer padding
    float d2i[6];   // network -> image boxes (used in postprocess)
    int resize_w = 0;
    int resize_h = 0;
    int pad_left = 0;
    int pad_top  = 0;

    // Compute both matrices.
    // Aligned with: ultralytics/utils/ops.py  letterbox()
    //   scale = min(net_w/img_w, net_h/img_h)
    //   tx/ty = integer LetterBox left/top padding
    // The matrices describe box coordinates; resize sampling separately applies
    // OpenCV's half-pixel convention.
    void compute(int img_w, int img_h, int net_w, int net_h);
};

// GPU preprocessing: letterbox + BGR->RGB + /255 -> float32 CHW planar.
// One kernel call per image in the batch.
//
//   src_d   : device BGR uint8 HWC, stride = src_w * 3
//   src_w/h : source image size
//   dst_d   : device float32 CHW output  (slot for this batch image)
//             caller must allocate 3 * net_w * net_h * sizeof(float) per image
//   net_w/h : network input size (e.g. 640x640)
//   d2i_d   : device float32[6]  inverse affine matrix (from AffineMatrix::d2i)
//   stream  : CUDA stream
void preprocess_gpu(
    const uint8_t* src_d, int src_w, int src_h,
    float*         dst_d, int net_w, int net_h,
    const float*   d2i_d,
    int            resize_w, int resize_h,
    int            pad_left, int pad_top,
    cudaStream_t   stream);
