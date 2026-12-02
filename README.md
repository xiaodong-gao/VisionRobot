# VisionRobot

VisionRobot 是一个 Windows 控制台程序。它用海康 MVS SDK 连续采集相机画面，再按当前任务模式把同一帧交给两条流水线之一：

- **analysis（光流分析）**：暗区 / 过曝掩膜、CLAHE、DIS 光流，以及前后向一致性和光度残差校验。
- **detect（目标检测）**：Lab 亮度通道 CLAHE，再由 TensorRT 10 运行 YOLO26 端到端检测。

`main` 不解析命令行。它只构造 `TaskManagement`，并传入初始 `TaskMode`。相机在整个进程里只打开一次；预览窗口里按键切换模式，不重新打开相机。

## 1. 代码结构

```
VisionRobot/
├── main.cpp                         进程入口，写死初始 TaskMode
├── VisionRobot.sln / .vcxproj       VS 工程，C++20，x64
├── management/
│   ├── TaskManagement.*             相机生命周期、取帧、模式分发、按键
│   ├── AnalysisManagement.*         单帧光流：窗口 Flow
│   └── DetectManagement.*           单帧检测：窗口 YOLO26
├── camera/
│   ├── camera_types.h               image_t、CameraStatusCode、CameraBase
│   └── MVSCamera.*                  海康 SDK 封装
├── cv/
│   ├── FlowEstimator.*              光流算法与可视化
│   ├── ImageFilter.*                邻域滤波。检测使用 3x3 高斯
│   ├── ImageEnhancement.*           对比度和细节增强。检测使用 CLAHE
│   └── ImagePreprocessor.*          按图像坐标 ROI 做高斯滤波和 CLAHE
├── ai/
│   ├── yolo26ob.*                   检测器对外接口（PIMPL）
│   ├── infer.cu / infer.cuh         TensorRT 10 引擎加载与 enqueueV3
│   ├── preprocess.cu / .cuh         GPU letterbox、归一化、HWC→CHW
│   └── postprocess.cu / .cuh        GPU 置信度过滤，框映射回原图
├── logger/
│   └── Logger.*                     spdlog 单例（滚动文件，可选 UI 回调）
├── recipe/json.hpp                  内置 nlohmann json，当前流水线未引用
├── models/
│   ├── yolo26n.pt / .onnx / .engine 权重、ONNX、本机 TensorRT 引擎
└── 3rdParty/spdlog-1.17.0/          随工程携带的 spdlog
```

### 分层

依赖从上到下，下层不回调上层业务：

```mermaid
flowchart TB
    main["main.cpp"] --> task["management / TaskManagement"]
    task --> analysis["AnalysisManagement"]
    task --> detect["DetectManagement"]
    task --> opened["OpenedCamera（TaskManagement.cpp 内部）"]
    analysis --> flow["cv / FlowEstimator"]
    detect --> prep["cv / ImagePreprocessor"]
    prep --> filt["cv / ImageFilter"]
    prep --> enh["cv / ImageEnhancement"]
    detect --> yolo["ai / Yolo26OB"]
    yolo --> cuda["preprocess.cu → infer.cu → postprocess.cu"]
    opened --> mvs["camera / MVSCamera"]
    mvs --> sdk["MvCameraControl"]
    mvs --> log["logger / Logger"]
    task --> log
    flow --> opencv["OpenCV"]
    filt --> opencv
    enh --> opencv
    yolo --> trt["TensorRT 10 + CUDA"]
```

| 层 | 职责 | 不负责 |
| --- | --- | --- |
| `main` | 选定启动模式并调用 `TaskManagement::run` | 相机、窗口、算法 |
| `TaskManagement` | 打开相机、循环取帧、按 `active_` 分发、处理按键、统一异常出口 | 光流公式、TensorRT |
| `AnalysisManagement` / `DetectManagement` | 打开自己的预览窗口，处理调用方给出的一帧 | 打开或关闭相机 |
| `FlowEstimator` / `ImageFilter` / `ImageEnhancement` / `Yolo26OB` | 纯算法：输入 `cv::Mat`，输出结果 | 采集、按键、模式 |
| `MVSCamera` | SDK 句柄、像素转换、曝光 / 触发 / 帧率 | 枚举设备、选择哪台相机 |
| `Logger` | 滚动日志文件 | 业务决策 |

设备枚举和 SDK 的 `MV_CC_Initialize` / `MV_CC_Finalize` 放在 `TaskManagement.cpp` 里的内部类 `OpenedCamera`。像素格式转换和抓图留在 `MVSCamera`。

### 对象生命周期

| 对象 | 创建 | 销毁 | 模式切换时 |
| --- | --- | --- | --- |
| `OpenedCamera` / `MVSCamera` | `run` 里 `open("0")` | `run` 正常结束或析构 | 保持打开 |
| `FlowEstimator` | 每次进入 analysis 的 `open` | `AnalysisManagement::close` | 丢掉，下一帧当作第一帧 |
| `Yolo26OB` | 第一次进入 detect 的 `open` | `DetectManagement::release` | 引擎保留，只关窗口 |
| OpenCV 窗口 `Flow` / `YOLO26` | 对应 `open` | 对应 `close` | 关掉旧窗口，打开新窗口 |
| CUDA stream、TensorRT engine | `Yolo26OB` 构造 | `Yolo26OB` 析构 | 随检测器保留 |

同一时刻只有一条流水线的窗口是打开的。`activate` 在切换前调用 `shutdown`，把已经打开的那条关掉。

## 2. 总体流程

```mermaid
flowchart TD
    start["main：TaskMode::Analysis"] --> run["TaskManagement::run"]
    run --> log["Logger::init vision_robot.log"]
    log --> cam["OpenedCamera::open 选择器 0"]
    cam --> act["activate 初始模式"]
    act --> loop{"循环"}
    loop --> grab["grab 超时 1000 ms"]
    grab -->|有新帧| dispatch{"active_"}
    grab -->|NO_NEW_FRAME| key["waitKey 1 ms"]
    dispatch -->|Analysis| ap["AnalysisManagement::process"]
    dispatch -->|Detect| dp["DetectManagement::process"]
    ap --> key
    dp --> key
    key -->|a| actA["activate Analysis"]
    key -->|d| actD["activate Detect"]
    key -->|q 或 Esc| stop["shutdown 窗口，close 相机，返回 0"]
    actA --> loop
    actD --> loop
    run -->|异常| err["shutdown，打印 Error，返回 1"]
```

### 启动

1. `main` 把 `run_mode` 设为 `TaskMode::Analysis`。要默认进入检测，改成 `TaskMode::Detect` 后重新编译。程序不读 `argc` / `argv`。
2. `run` 初始化日志文件 `vision_robot.log`，打印按键说明。
3. `OpenedCamera::open("0")` 初始化 MVS SDK、枚举相机、打开下标 0 的设备、关闭触发、读取宽高、开始采集，并分配 `width * height * 3` 的 BGR 缓冲。
4. `activate(mode)` 打开对应流水线。相机在此之后不再重新打开。

### 主循环

取帧、算法、显示和按键在同一个线程里完成。当前任务是 `TaskMode` 枚举，按键先变成 `TaskSignal`，再 `switch` 到对应任务。这一路没有互斥锁。

1. `grab(frame, 1000)`。超时或暂时没有新帧时返回 `false`，循环继续等按键，不把空图送进算法。
2. 有帧时按 `active_` 调用 `analysis_.process` 或 `detect_.process`，再把返回的图显示出来。
3. `cv::waitKey(1)` 得到按键，`signal_from_key` 把它收成 `TaskSignal`：
   - `a` / `A`：`TaskSignal::Analysis`，切到光流。
   - `d` / `D`：`TaskSignal::Detect`，切到检测。第一次加载 `./models/yolo26n.engine`。
   - `q` / `Q` / `Esc`：`TaskSignal::Quit`，退出循环。
   - 其他键：`TaskSignal::None`，任务不变。

`activate` 发现目标模式已经打开时直接返回。否则先 `shutdown`（关掉当前窗口；光流还会释放 `FlowEstimator`），再打开目标流水线，并打印 `mode=analysis` 或 `mode=detect`。

### 退出

正常退出先关窗口，再 `camera.close()`：停采集、关设备、销毁句柄、`MV_CC_Finalize`。任一步抛出 `std::exception` 时，先 `shutdown`，向 stderr 打印 `[Error] ...`，进程返回 `1`。`OpenedCamera` 析构也会尝试 `close`，避免异常路径漏关 SDK。

## 3. 相机采集

`TaskManagement` 不直接调 SDK。打开路径在 `OpenedCamera`，取像素在 `MVSCamera::get_image`。

```mermaid
flowchart TD
    init["MV_CC_Initialize"] --> enum["枚举 GigE / USB / GenTL"]
    enum --> list["打印 camera i serial"]
    list --> pick{"选择器"}
    pick -->|纯数字| idx["当作枚举下标"]
    pick -->|其他字符串| sn["按序列号匹配"]
    idx --> handle["MVSCamera::init 创建句柄"]
    sn --> handle
    handle --> open["open：打开设备，策略 LatestImagesOnly"]
    open --> trig["set_camera_trigger off"]
    trig --> size["frame_size 读 Width / Height"]
    size --> grab["grab：StartGrabbing"]
    grab --> loop["get_image"]
    loop --> buf["GetImageBuffer"]
    buf -->|NODATA 或 NOOUTBUF| none["返回 NO_NEW_FRAME"]
    buf --> pix{"像素格式"}
    pix -->|已是目标尺寸的 Mono8 或 BGR8| copy["memcpy"]
    pix -->|其他格式| conv["ConvertPixelTypeEx → BGR8"]
    copy --> fit{"源尺寸等于目标尺寸"}
    conv --> fit
    fit -->|否| resize["INTER_AREA 缩放到查询到的宽高"]
    fit -->|是| wrap["Mat 头指向同一块缓冲，不再 clone"]
    resize --> wrap
```

当前选择器固定为 `"0"`。纯数字按枚举顺序当下标；其他字符串与 GigE / USB 序列号比较。找不到设备、枚举为空、初始化失败都会抛异常。

主循环不加载相机配置文件，也不调用 `set_capture_size`，因此使用相机当前的 `Width` / `Height`。关闭触发失败只打印警告，保留相机原有触发模式。抓图策略是 `MV_GrabStrategy_LatestImagesOnly`；设置失败同样只告警。

`get_image` 写入 `OpenedCamera` 持有的那块缓冲。`grab` 只包一层 `cv::Mat` 头，不再整帧 `clone`。这块内存保持到下一次 `grab`，所以流水线必须在本次循环内读完。`imshow` 会把要显示的图拷进窗口位图，因此下一次抓图不会改掉已经画出来的画面。`MV_E_NODATA` 和 `MV_E_NOOUTBUF` 映射为 `NO_NEW_FRAME`。

`CameraBase` 还声明了曝光、触发、帧率的读写。主循环只用到触发关闭和帧尺寸查询，其余接口供相机对象本身使用。

## 4. 光流分析流程

`AnalysisManagement::process` 直接把 BGR 交给 `FlowEstimator::process`。灰度在工作分辨率上转换一次：宽于 1280 时先缩小，再转灰度，不再对原始大图做一次会被丢掉的转换。`arrowImage` 显示在窗口 `Flow`。`ready == true` 且帧序号能被 30 整除时，控制台打印平均光流、有效比例和 fps。第一帧 `ready` 为 false，不打印。

```mermaid
flowchart TD
    bgr["输入 BGR"] --> fit{"宽度大于 1280"}
    fit -->|是| down["INTER_AREA 缩到宽 1280，记录 scale"]
    fit -->|否| keep["scale = 1"]
    down --> gray["只在工作分辨率上转灰度"]
    keep --> gray
    gray --> mask["光照掩膜，缓冲复用"]
    mask --> clahe["灰度 CLAHE，两块缓冲交替"]
    clahe --> first{"已有同尺寸上一帧"}
    first -->|否| hold["保存 enhanced 和 valid，拷贝 arrowImage，ready = false"]
    first -->|是| dis["DIS：前向 prev→curr，后向 curr→prev"]
    dis --> rel["可靠掩膜，坐标网格和 remap 缓冲复用"]
    rel --> zero["掩膜外光流置 0，求 meanX / meanY / validRatio"]
    zero --> vis["绿色箭头 + 两行文字，不生成 HSV 伪彩"]
    vis --> store["更新 prev，ready = true，fps = 1000 / 本帧耗时"]
```

### 光照掩膜

在工作灰度上：

- 像素 `<= 5` 为暗区 `darkMask`。
- 像素 `>= 250` 为过曝 `overMask`。
- 有效掩膜是二者并集的反相，再用 `5x5` 椭圆核腐蚀。
- `meanBrightness`、`darkRatio`、`overRatio` 都在这张灰度上统计，比例是百分比。

### 光流与可靠性

构造参数：CLAHE clip `2.0`、瓦片 `8x8`。DIS 使用 `PRESET_MEDIUM`，finest scale `1`，梯度下降 `16` 次，patch `8`，stride `4`，变分细化 `3` 次。

从第二帧起计算前向和后向光流。一个像素进入 `reliableMask` 必须同时满足：

1. 上一帧该点有效，且沿前向光流采样到的当前有效掩膜也为有效。
2. 前向加后向的误差不超过 `1.5` 像素。
3. 上一帧增强图与“用前向光流把当前增强图扭回来”的绝对差不超过 `35`。

掩膜外的光流被清零。`meanX` / `meanY` 只在可靠区域内取均值。`validRatio` 是可靠像素占工作图像素的百分比。`flowX` / `flowY` 是工作分辨率上的像素位移，不是原相机分辨率。

### 显示

- 实时循环不生成 HSV 伪彩。`save` 需要 `flow.png` 时才用 `flowX` / `flowY` 现算：色调表示方向，亮度表示幅值，`maxFlowDisplay = 10`，不可靠像素为黑。
- 箭头画在复用的工作图副本上，步长 `24` 像素，长度小于 `0.5` 像素的跳过，颜色为绿色。
- 图像左上角叠加 FPS、平均亮度、暗区 / 过曝比例，以及平均光流、有效比例、scale。
- `fps` 只统计 `FlowEstimator::process` 内部耗时，不含取帧和 `imshow`。

`FlowEstimator::save` 可以写出 `original.png`、`enhanced.png`、`dark_mask.png`、`over_mask.png`、`flow.png`、`flow_mask.png` 和 `flow_xy.yml`。`flow.png` 在 `flowColor` 为空时临时计算。这些结果与估计器内部缓冲共用内存，必须在下一次 `process` 之前使用。分析循环没有调用 `save`。

## 5. 目标检测流程

第一次 `DetectManagement::open` 创建 `ImagePreprocessor`，并用下面的配置构造 `Yolo26OB`。每一帧由预处理器按 ROI 滤波和增强，再送进检测。没有设置 ROI 时处理整幅图。ROI 使用相机图像坐标，超出画面的部分会被裁掉：

| 项 | 值 |
| --- | --- |
| 引擎 | `./models/yolo26n.engine`（相对工作目录） |
| 输入名 | `images` |
| 输出名 | `output0` |
| 置信度 | `0.25`，严格大于该值才保留 |

之后再次进入检测只重建窗口 `YOLO26`，不重新加载引擎。

```mermaid
flowchart TD
    frame["相机 BGR"] --> roi{"已设置 ROI"}
    roi -->|否| whole["整幅图"]
    roi -->|是| clip["裁到图像内的矩形"]
    whole --> gauss["ImageFilter::Gaussian 3x3"]
    clip --> gauss
    gauss --> clahe["ImageEnhancement::CLAHE"]
    clahe --> chunk["按 max_batch 切块；实时循环每次一张"]
    chunk --> letter["GPU letterbox，BGR→RGB，/255，HWC→CHW"]
    letter --> trt["TensorRT enqueueV3"]
    trt --> post["GPU：score 过滤，反映射，夹紧到原图"]
    post --> draw["在增强图上直接画框，不再 clone"]
    draw --> show["imshow YOLO26"]
    show --> print{"帧序号 % 30 == 0"}
    print -->|是| text["打印类别、框、置信度、三段耗时"]
```

检测框画在增强后的 BGR 上，尺寸与相机帧相同。高斯滤波只去掉细噪声。CLAHE 在 Lab 的 L 通道上拉局部对比度，a/b 保持不动。`infer` 先把像素拷进 pinned memory，再在这张图上画框。实时路径每帧只调用单张 `infer`，内部仍走批处理实现。

### 引擎约定

加载时检查：

- 恰好两个 I/O tensor，名称必须是 `images` 和 `output0`。
- 输入 `[batch, 3, H, W]`。`batch < 0` 表示动态 batch，运行时 batch 不超过 optimization profile 0 的最大值。
- 输出 `[batch, max_det, 6]`：`x1, y1, x2, y2, confidence, class_id`，坐标在网络输入空间。
- 模型导出时已经做了端到端抑制，这里不再跑 NMS。空槽位的 score 为 0。

固定 batch 的引擎每次仍按满 batch 运行。不足的槽位重复最后一张真实图像，对应输出丢弃。动态 batch 在执行前 `set_run_dims`。多块推理的 preprocess / inference / postprocess 时间会累加到 `last_timing()`。

### GPU 步骤

每一张图：

1. 计算 letterbox。`scale = min(net_w / img_w, net_h / img_h)`，缩放尺寸用 ties-to-even，左右 / 上下 padding 取整，填充值 114。几何与 Ultralytics `letterbox` 对齐。
2. 图像拷到 pinned host，再异步拷到 device。前 32 字节存放反映射矩阵 `d2i`。
3. `preprocess_gpu` 在同一条 CUDA stream 上做 letterbox、BGR→RGB、除以 255、写成 float32 CHW。
4. `infer.cu` 绑定 `images` 与 `output0`，调用 `enqueueV3`。
5. `postprocess_gpu_ex` 保留有限且 score 严格大于 `0.25` 的框，用反映射回到源图，并夹紧到 `[0, img_w] x [0, img_h]`。
6. 检测结果异步拷回 host，同步 stream，转成 `Yolo26OBDetection`。

`draw` 按类别上色画矩形，标签为 `类别名 置信度`。类别名是 80 个 COCO 名，未知 id 显示 `unknown`。

控制台每 30 帧打印一次，从第 0 帧开始。内容是检测条数、每个框，以及 preprocess / inference / postprocess 毫秒数。

## 6. 日志

`Logger` 是进程内单例。`TaskManagement::run` 调用 `init("vision_robot.log")`，重复 init 不会重建。

- 文件 sink：单个文件最大 10 MB，保留 3 个滚动文件。
- 格式：`[日期 时间.毫秒] [级别] 消息`。
- Debug：级别 debug，并额外输出到彩色控制台。info 及以上立即 flush。
- Release：级别 info，只有文件。
- `node` 写 info，并可转给 UI 回调。`hot` 仅在 debug 级别启用时写 debug，不推 UI。
- 当前主循环没有设置 UI 回调。相机打开、关闭、取图失败等由 `MVSCamera` 写入该日志。模式和检测结果仍直接打到 stdout。

## 7. 模型

检测循环不读图片文件，只把 CLAHE 后的相机帧送进 `infer`。引擎必须用当前 GPU 和当前 TensorRT 重新生成。工程里的 CUDA 目标是 `sm_86`。

用 Ultralytics 导出端到端 ONNX：

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
model.export(format="onnx", dynamic=True, imgsz=640, simplify=True, end2end=True)
```

再用 `trtexec` 生成本机引擎：

```powershell
trtexec --onnx=models/yolo26n.onnx `
  --minShapes=images:1x3x640x640 `
  --optShapes=images:4x3x640x640 `
  --maxShapes=images:8x3x640x640 `
  --saveEngine=models/yolo26n.engine
```

和官方 Python 对比时，模型、图像、输入尺寸、置信度和方形 letterbox（`rect=False`）要一致。TensorRT 与 PyTorch 的浮点结果不会逐位相同；类别、数量和顺序应一致，坐标和置信度应接近。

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

## 8. 构建与运行

用 Visual Studio 打开 `VisionRobot.sln`，生成 `Release|x64` 或 `Debug|x64`。工程是控制台程序，语言标准 C++20，编译选项 `/utf-8`。

链接：

| 库 | 工程中的版本 / 名称 |
| --- | --- |
| OpenCV | 4.14，`opencv_world4140`（Debug 为 `opencv_world4140d`） |
| TensorRT | 10，`nvinfer_10` |
| CUDA | `cudart`，编译架构 `compute_86,sm_86`，CUDA 13.2 targets |
| 海康 MVS | `MvCameraControl` |
| spdlog | 源码在 `3rdParty/spdlog-1.17.0`，头文件直接包含 |

包含目录和库目录写在 `VisionRobot.vcxproj`。本机路径分别指向 TensorRT 10.16、OpenCV 4.14 和 MVS SDK；换机器时要改这些路径，并保证运行时能找到对应 DLL。

```powershell
.\x64\Release\VisionRobot.exe
```

工作目录需要能访问 `./models/yolo26n.engine`。只有切到检测或启动模式就是检测时才会加载它。预览窗口：

- `a`：光流窗口 `Flow`
- `d`：检测窗口 `YOLO26`
- `q` 或 `Esc`：停止并关闭相机

## 9. 性能：内存、带宽、延迟、处理机调度

取帧、算法和显示在同一个线程里顺序执行。当前任务由 `TaskMode` 决定，按键先收成 `TaskSignal` 再切换，中间不加锁。光流箭头图和检测增强图仍各有两块缓冲，下一次 `process` 写另一块。优化不改变光流阈值、CLAHE 参数和检测框结果。

| 环节 | 原来每帧多做的事 | 现在 |
| --- | --- | --- |
| 取帧 | SDK 缓冲再 `clone` 一整帧 BGR | 只包 `Mat` 头，算法直接读这块缓冲 |
| 光流灰度 | 调用方先转全分辨率灰度；宽度超过 1280 时这次结果被丢掉 | 只在缩小后的工作图上转一次 |
| 光流工作缓冲 | 掩膜、remap、增强图每帧重新分配 | 掩膜、remap、箭头图复用；增强图和有效掩膜两块交替，避免写坏上一帧 |
| 光流坐标 | 逐像素标量循环生成 `mapX/mapY` | 坐标网格只建一次，之后用 SIMD `add` |
| 光流伪彩 | 每帧做极坐标、HSV 和颜色转换，但窗口不用它 | 只有 `save` 写 `flow.png` 时才算 |
| 检测预处理 | `split` / `merge` 把 L、a、b 各拷两遍，再 `clone` 一张图用来画框 | 只拷 L 通道；画框直接写在增强图上 |
| 检测上传 | 按行 `memcpy` 到 pinned memory，并每帧分配 bindings | 连续图像一次拷贝；bindings 在加载引擎时分配 |

`FlowEstimator::process` 返回的大图与内部缓冲共享。箭头图保留两帧，下一次 `process` 写的是另一块。检测的滤波和增强每次返回新图，`imshow` 返回后即可释放。

任务切换在同一线程里用枚举完成：按键变成 `TaskSignal`，`switch` 调用 `activate(TaskMode)`。不使用互斥锁，也不再单独做线程优先级调度。采集策略仍是 `LatestImagesOnly`。算法忙的时候，新帧留在 SDK 里，下一次 `grab` 拿到的是当时最新的一帧。DIS 的前向和后向仍然串行。

检测仍要把整帧从内存搬到 GPU：CLAHE 在 CPU，letterbox 在 GPU。pinned memory 只分配一次，之后按相机分辨率复用。推理用最高优先级、不绑定默认流的 CUDA stream。preprocess、`enqueueV3`、postprocess 在这条 stream 上串行，算完才读回框。固定 batch 的引擎仍会按满 batch 重复最后一张图；动态 batch 的引擎按实际张数运行。

## 10. 关键参数

| 位置 | 参数 | 当前值 |
| --- | --- | --- |
| `main.cpp` | 启动模式 | `TaskMode::Analysis` |
| `OpenedCamera::open` | 相机选择器 | `"0"` |
| 主循环 | 取帧超时 | `1000` ms |
| 主循环 | 按键等待 | `1` ms |
| `FlowEstimator` | 工作图最大宽度 | `1280` |
| `FlowEstimator` | 暗区 / 过曝阈值 | `5` / `250` |
| `FlowEstimator` | 前后向误差 / 光度残差 | `1.5` px / `35` |
| `FlowEstimator` | 掩膜腐蚀、箭头步长、显示幅值上限 | `5`、`24`、`10` |
| `FlowEstimator` / `ImageEnhancement::CLAHE` | CLAHE | clip `2.0`，瓦片 `8x8` |
| `DetectManagement` | 高斯滤波 | `3x3` |
| `DetectManagement` | 引擎、置信度 | `./models/yolo26n.engine`，`0.25` |
| `Logger` | 文件 | `vision_robot.log`，10 MB × 3 |
| 控制台摘要 | 打印周期 | 每 30 帧 |
