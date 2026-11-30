#pragma once
#include <cuda_runtime.h>
#include <vector>

// =============================================================================
// postprocess.cuh  --  YOLO26 end2end (NMS-in-model) postprocessing
//
// Engine IO layout:
//   [0] images   Input  [-1, 3, net_h, net_w]   float32
//   [1] output0  Output [-1, max_det, 6]         float32
//
// output0 per-slot layout  [b, i, 0..5]:
//   [0] x1        top-left  x,  network coordinate space  [0, net_w]
//   [1] y1        top-left  y,  network coordinate space  [0, net_h]
//   [2] x2        bot-right x,  network coordinate space
//   [3] y2        bot-right y,  network coordinate space
//   [4] score     confidence (already post-NMS; 0.0 for empty slots)
//   [5] class_id  float32, cast to int
//
// NMS has already been applied inside the model (end2end export).
// Empty / padding slots have score == 0.0.
//
// Postprocessing steps performed by the GPU kernel:
//   1. Filter: score > conf_thresh (same strict comparison as Ultralytics)
//   2. Validate: coordinates, score, and class value are finite
//   3. Apply official integer-padding/gain transform to original coordinates
//   4. Clamp to [0,img_w]x[0,img_h] (matches Ultralytics clip_boxes)
//   5. Atomic slot write into d_out
//
// Export command:
//   model.export(format="onnx", dynamic=True, end2end=True, imgsz=640)
// =============================================================================

struct Detection {
    float left;        // x1 in original image pixel space
    float top;         // y1 in original image pixel space
    float right;       // x2 in original image pixel space
    float bottom;      // y2 in original image pixel space
    float confidence;  // class confidence score
    int   class_id;    // integer class index
};

// =============================================================================
// postprocess_gpu  --  backward-compatible single-image API
//
// Does NOT apply post-affine image-space clamping (img_w/img_h unknown).
// Prefer postprocess_gpu_ex when original image size is available.
// =============================================================================
void postprocess_gpu(
    const float* d_output,   // device float32 [batch, max_det, 6]
    int          ibatch,
    int          max_det,
    int          net_w,  int net_h,
    float        conf_thresh,
    const float* d2i,        // device float32[6] inverse affine for this image
    Detection*   d_out,      // device Detection[max_det]  (caller allocates)
    int*         d_out_count,// device int[1]              (caller allocates)
    cudaStream_t stream);

// =============================================================================
// postprocess_gpu_ex  --  extended API with original image size
//
// Enables accurate post-affine clamping to [0,img_w] x [0,img_h].
// This matches Ultralytics clip_boxes() and should be preferred.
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
    cudaStream_t stream);

// =============================================================================
// parse_detections  --  host helper
// =============================================================================
std::vector<Detection> parse_detections(const Detection* host_dets, int valid_count);
