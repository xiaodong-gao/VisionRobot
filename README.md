# VisionRobot

VisionRobot captures frames from a Hikvision camera and runs one of two tasks:

- `analysis`: optical flow, with illumination masks and a reliability check
- `detect`: CLAHE preprocess, then YOLO26 object detection on TensorRT 10

`main` does not parse command-line arguments. It passes a `TaskMode` flag to `TaskManagement`, which owns the camera and can switch pipelines while grabbing.

## Layout

| Path | Role |
| --- | --- |
| `main.cpp` | Process entry. Builds `TaskManagement` and passes the initial `TaskMode` flag. |
| `management/TaskManagement.*` | Enumerates the camera, owns one `MVSCamera`, grabs every frame, and dispatches it to the pipeline selected by the mode flag. |
| `management/AnalysisManagement.*` | Optical flow for one supplied frame. Shows the arrow image and prints a summary every 30 frames. |
| `management/DetectManagement.*` | CLAHE and YOLO26 for one supplied frame. Draws boxes and prints a summary every 30 frames. |
| `camera/camera_types.h` | `image_t`, `CameraStatusCode`, and the `CameraBase` interface. |
| `camera/MVSCamera.*` | Hikvision MVS SDK wrapper used by the main loop: open, grab, pixel conversion, exposure, trigger, frame rate, and frame size. |
| `cv/FlowEstimator.*` | Resize, illumination masks, CLAHE, DIS optical flow, forward-backward and photometric checks, visualization. |
| `cv/ImagePreprocessor.*` | Detection preprocess. CLAHE on the L channel of Lab, then back to BGR. |
| `ai/yolo26ob.*` | Public TensorRT detector: load engine, batch split, timing, COCO names, and box drawing. |
| `ai/infer.cu` | TensorRT 10 engine load and `enqueueV3`. |
| `ai/preprocess.cu` | GPU letterbox, BGR to RGB, normalize, HWC to CHW. |
| `ai/postprocess.cu` | GPU confidence filter and map boxes back to the source image. |
| `logger/Logger.*` | spdlog wrapper (rotating file, optional UI callback). `TaskManagement` initializes it, and `MVSCamera` writes camera logs there. |
| `recipe/json.hpp` | Vendored JSON header. Not referenced by the current pipeline. |
| `models/` | `yolo26n.pt`, `.onnx`, and `.engine`. Only `detect` loads the engine. |
| `3rdParty/spdlog-1.17.0/` | Bundled spdlog. |

```mermaid
flowchart TD
    main["main.cpp<br/>TaskMode flag"] --> task["TaskManagement::run"]
    task --> camera["MVSCamera get_image"]
    camera --> flag{"TaskMode"}
    flag -->|Analysis| analysis["AnalysisManagement::process"]
    flag -->|Detect| detect["DetectManagement::process"]
    analysis --> flow["FlowEstimator"]
    detect --> prep["ImagePreprocessor"]
    prep --> yolo["Yolo26OB"]
    yolo --> cuda["preprocess.cu -> TensorRT -> postprocess.cu"]
    keys["a / d"] --> flag
```

## Startup

1. `main` sets `run_mode`. The source default is `TaskMode::Analysis`. Change it to `TaskMode::Detect` to start in detection.
2. `TaskManagement::run` initializes the logger, opens camera `"0"` through `MVSCamera`, and calls `activate` with that flag. The camera stays open for the whole process.
3. A pure digit selector is a device index from enumeration order. Any other string is matched against the GigE or USB serial number. The selector is fixed at `"0"`.
4. Each grabbed BGR frame goes to `AnalysisManagement::process` or `DetectManagement::process`, depending on `active_`.
5. Keys in the preview window change the flag without reopening the camera: `a` selects analysis, `d` selects detect, and `q` or `Esc` quits. Switching closes the previous window. Entering analysis creates a new `FlowEstimator`, so the next frame is treated as the first frame. The YOLO engine is loaded on the first switch to detect and kept for later switches.
6. A missing camera or a later runtime error is printed as `[Error] ...` and the process returns `1`. Quit closes the active window, the camera, and the MVS SDK.

## Shared camera path

`TaskManagement` opens the camera directly with `MVSCamera`:

1. `MV_CC_Initialize`.
2. Enumerate GigE, USB, and GenTL devices. Fail if the list is empty. Print `camera[i] serial=...` for each device.
3. Resolve the selector to one `MV_CC_DEVICE_INFO`.
4. `MVSCamera::init` creates an SDK handle. `open` opens the device and sets the grab strategy to latest-image-only. The main loop does not load a camera configuration file and does not override width or height.
5. Turn trigger mode off. A failure here is only a warning; the camera keeps its current trigger mode.
6. `MVSCamera::frame_size` reads `Width` and `Height`. `grab` starts acquisition, then the loop allocates a BGR buffer of `width * height * 3`.

`OpenedCamera::grab(bgr, timeout_ms)` waits up to the given timeout and calls `MVSCamera::get_image`. `TaskManagement` uses `1000` ms.

1. `MV_CC_GetImageBuffer`. `MV_E_NODATA` and `MV_E_NOOUTBUF` become `false`, and the loop keeps waiting.
2. If the frame is already Mono8 or packed BGR8 at the destination size, copy it. Any other pixel type goes through `MV_CC_ConvertPixelTypeEx` to BGR8.
3. If the source size differs from the queried frame size, resize with `INTER_AREA`.
4. Clone the buffer into `bgr`, so the caller owns an independent `CV_8UC3` image. The buffer is reused on the next grab.

`close` stops grabbing, closes the device, destroys the camera handle, and calls `MV_CC_Finalize`. The camera object also closes itself if the loop exits through an exception.

## Analysis flow

`TaskManagement` grabs the frame. `AnalysisManagement::open` creates `FlowEstimator` and a window named `Flow`. `process` handles that one frame.

```mermaid
flowchart TD
    grab["TaskManagement grab"] --> gray["BGR to gray"]
    gray --> process["FlowEstimator::process"]
    process --> show["imshow Flow: arrowImage"]
    show --> log{"ready and frame % 30 == 0"}
    log -->|yes| print["print mean flow, valid ratio, fps"]
    log -->|no| key["TaskManagement reads a / d / q"]
    print --> key
```

`FlowEstimator` is constructed each time analysis is activated. CLAHE uses clip limit `2.0` and an `8x8` tile grid. DIS uses `PRESET_MEDIUM`, finest scale `1`, `16` gradient-descent iterations, patch size `8`, patch stride `4`, and `3` variational refinement iterations.

`process` runs these steps on every frame:

1. If the width is above `1280`, scale the BGR image down with `INTER_AREA` and record `scale`. Otherwise `scale` is `1`. Gray is either the caller's gray image or a fresh conversion of the resized BGR image.
2. Build illumination masks. Pixels at or below `5` are dark. Pixels at or above `250` are overexposed. The valid mask is the inverse of their union, then eroded by a `5x5` ellipse. `darkRatio`, `overRatio`, and `meanBrightness` come from this gray image.
3. Apply CLAHE to the working gray image and store it as `enhanced`.
4. On the first frame, keep `enhanced` and the valid mask, set `arrowImage` to the working BGR image, leave `ready == false`, and return. There is no flow yet.
5. From the second frame, compute forward DIS flow (previous to current) and backward flow (current to previous).
6. Build `reliableMask`. A pixel must pass all of these checks:
   - It was valid in the previous frame, and the current valid mask sampled along the forward flow is valid.
   - Forward-backward error is at most `1.5` pixels.
   - Absolute difference between the previous enhanced image and the current enhanced image warped by the forward flow is at most `35`.
7. Zero the flow outside `reliableMask`. Split it into `flowX` and `flowY`. `meanX` and `meanY` are the mean inside the mask. `validRatio` is the percentage of reliable pixels.
8. Colorize the flow in HSV. Hue is the direction, value is the magnitude scaled by `maxFlowDisplay = 10`, and unreliable pixels are black.
9. Draw green arrows every `24` pixels on a copy of the working BGR image. Arrows shorter than `0.5` pixels are skipped. Overlay FPS, brightness, dark and overexposed ratios, mean flow, valid ratio, and scale.
10. Store the current enhanced image and valid mask for the next frame, set `ready = true`, and set `fps` from the time spent inside `process`.

The window shows `arrowImage`. Every 30 ready frames the console prints frame index, mean X/Y, valid ratio, and fps.

`FlowEstimator::save` can write `original.png`, `enhanced.png`, `dark_mask.png`, `over_mask.png`, `flow.png`, `flow_mask.png`, and `flow_xy.yml`. The analysis loop does not call it.

## Detect flow

On the first activation, `DetectManagement::open` creates `ImagePreprocessor`, loads `./models/yolo26n.engine` with input `images`, output `output0`, and confidence `0.25`, and opens a window named `YOLO26`. Later activations reuse the engine and only recreate the window. `process` handles one frame from `TaskManagement`.

```mermaid
flowchart TD
    grab["TaskManagement grab"] --> clahe["ImagePreprocessor: Lab L-channel CLAHE"]
    clahe --> infer["Yolo26OB::infer"]
    infer --> gpu["GPU letterbox and normalize"]
    gpu --> trt["TensorRT enqueueV3"]
    trt --> post["GPU filter and map boxes back"]
    post --> draw["draw boxes on a clone of the enhanced frame"]
    draw --> show["imshow YOLO26"]
    show --> log{"frame % 30 == 0"}
    log -->|yes| print["print class, box, confidence, and timing"]
    log -->|no| key["TaskManagement reads a / d / q"]
    print --> key
```

`ImagePreprocessor::process` rejects anything that is not a non-empty `CV_8UC3` image. It converts BGR to Lab, runs CLAHE (`2.0`, `8x8`) on L, and converts back to BGR. The image size does not change. Detection boxes are therefore in this enhanced frame, which has the camera frame size.

`Yolo26OB` loads the engine at construction and checks the contract:

- Exactly two I/O tensors.
- Input shape `[batch, 3, H, W]`. A negative batch means a dynamic engine; the runtime batch is capped by optimization profile 0.
- Output shape `[batch, max_det, 6]`: `x1, y1, x2, y2, confidence, class_id` in network coordinates. The model already suppressed duplicate boxes, so this code does not run NMS.

Each `infer` call, including a one-image call, goes through the batch runner:

1. Split the input list into chunks of at most `max_batch`. A fixed-batch engine still runs at its full batch; extra slots repeat the last real image and their outputs are discarded.
2. For each slot, compute the letterbox affine (`scale = min(net_w/img_w, net_h/img_h)`, integer padding, pad color 114), copy the BGR image to pinned host memory, and copy it to the device.
3. `preprocess_gpu` letterboxes, swaps BGR to RGB, divides by 255, and writes float32 CHW into the engine input.
4. `infer.cu` binds `images` and `output0`, then calls TensorRT `enqueueV3` on the same CUDA stream.
5. `postprocess_gpu_ex` keeps finite boxes whose score is strictly above `0.25`, maps them back with the inverse letterbox, and clamps them to the source image.
6. Copy detections to the host and return `Yolo26OBDetection` values. `last_timing()` reports preprocess, inference, and postprocess milliseconds. A dynamic batch that is split adds those times across chunks.

`draw` paints one colored rectangle and a `class confidence` label per detection. Class names are the 80 COCO names; an unknown id is printed as `unknown`.

Every 30 frames the console prints the detection list and the three timing values. The first frame is included.

## Model format

Export ONNX with Ultralytics, then build an engine for the current GPU with `trtexec`:

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
model.export(format="onnx", dynamic=True, imgsz=640, simplify=True, end2end=True)
```

```powershell
trtexec --onnx=models/yolo26n.onnx `
  --minShapes=images:1x3x640x640 `
  --optShapes=images:4x3x640x640 `
  --maxShapes=images:8x3x640x640 `
  --saveEngine=models/yolo26n.engine
```

The engine depends on the TensorRT version and the GPU architecture. Rebuild it after changing either one. The CUDA build targets `sm_86`.

To compare with official Python, use the same model, images, input size, confidence, and square letterbox (`rect=False`). TensorRT and PyTorch have normal floating-point differences: class, count, and order should match, and coordinates and confidence should be close, but they are not bit-identical.

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
results = model.predict(
    ["images/bus.jpg", "images/zidane.jpg"],
    imgsz=640,
    conf=0.25,
    batch=2,
    rect=False,
    device=0,
)
```

The live detect loop does not read image files. It sends the CLAHE-enhanced camera frame to `infer`.

## Build and run

Open `VisionRobot.sln` and build `Release|x64` or `Debug|x64`. The project is a console application, C++20, with `/utf-8`. It links OpenCV 4.14 (`opencv_world4140`), TensorRT 10 (`nvinfer_10`), the MVS camera library (`MvCameraControl`), and the CUDA runtime. Include and library directories are set in `VisionRobot.vcxproj`.

```powershell
.\x64\Release\VisionRobot.exe
```

The executable takes no arguments. `main.cpp` sets the initial flag, `TaskMode::Analysis` by default. The camera opens once. In the preview window:

- `a` switches to optical flow (`Flow`)
- `d` switches to YOLO26 (`YOLO26`). The first switch loads `./models/yolo26n.engine` relative to the working directory
- `q` or `Esc` stops and closes the camera
