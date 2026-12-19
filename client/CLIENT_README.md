# 指间控客户端

建议项目名称：**指间控 基于视觉手势识别的鼠标交互系统**。

该包用于另一台 Windows 电脑，使用内置前置摄像头和 CPU 推理。已包含训练好的 YOLO 416 模型及上游预训练的 MediaPipe 手部关键点模型，无需连接训练服务器或重新训练。没有包含 Python 和依赖包，首次安装需要联网。新电脑的实际帧率需在该电脑上测量。

## 首次运行

1. 安装 64 位 Python 3.11、3.12 或 3.13，安装程序来自 https://www.python.org/downloads/windows/ 。安装时启用 Python Launcher 或加入 PATH。
2. 将 ZIP 完整解压到普通文件夹，例如 `D:\gesture_mouse_client`，不要直接在压缩包窗口里运行。
3. 双击 `01_setup_windows.cmd`。它只在当前文件夹建立 `.venv`，安装 CPU 版 PyTorch 和客户端依赖。窗口显示 `Setup complete` 后按任意键关闭。
4. 双击 `02_start_camera.cmd`，默认打开摄像头 0。先确认画面和手势识别，再按空格启用鼠标控制。

旧客户端升级后也要重新运行 `01_setup_windows.cmd`，安装新增依赖。程序启动时只预览；在预览窗口按空格启用，再次按空格暂停，Esc/Q 退出。把物理鼠标移到主屏角落可紧急暂停。

## 新版手势

掌心朝向摄像头，保持手腕与手指关节可见，无名指、小指自然放松：

- 食指、中指伸直、拇指展开，保持约 0.2 秒进入控制；移动手掌带动光标。
- 食指弯下是左键按下，伸直是松开；一次弯伸是单击，保持弯曲移动是拖拽。
- 中指弯下是右键按下，伸直是松开；另一根手指可以有轻微联动。
- 食指连续弯伸两次是双击，速度需符合 Windows 双击设置。
- 两指伸直、按键已松开时，拇指收向食指根部并保持约 0.18 秒进入滚动模式；上下移动手掌滚动，拇指展开后返回移动。
- 两指同时弯曲或手离开画面会释放按键并停止；恢复时先伸直两指、展开拇指。

张掌不再是暂停手势。暂停使用空格。退出滚动与重新入镜会保留光标位置，再以当前手掌建立移动起点。

默认按键采用两指弯曲程度的差值。先伸直两指、展开拇指保持约 0.2 秒，程序记录自然姿态的角度基线。预览中的 `Delta` 是“食指弯曲增量 − 中指弯曲增量”：达到 +20° 持续 70 ms 按下左键，达到 −20° 持续 70 ms 按下右键；差值回到对应方向的 8° 以内，持续 50 ms 松开。主动手指还需比基线弯曲至少 10°，避免只伸直另一根手指时误触。按键保持期间主动手指恢复到基线附近也会松开。丢手、暂停或两指都深度弯曲会释放按键并清除基线，恢复后先重新保持中立姿态。

预览显示 Index（食指关节内角）、Middle（中指关节内角）、Thumb（拇指展开比例）及当前状态。关节内角 ≥140° 用于中立姿态确认，两指同时 ≤130° 时停止。差值模式不要求被带动的另一根手指严格保持伸直。参数属于初始设置，实际误触情况需实测。可以调整差值门槛：

```bat
02_start_camera.cmd --difference-press 20 --difference-release 8
```

需要恢复独立角度判定时可运行（示例为原来的较严格阈值）：

```bat
02_start_camera.cmd --button-source angles --release-angle 145 --bend-angle 110 --press-ms 70
```

这些参数只调整交互判断，不重新训练模型。个人摄像头上的手感与成功率尚需实测；旧版 YOLO 图片 FPS 不含关键点识别耗时。

## 摄像头打不开

先用 Windows 相机确认内置摄像头可用，再关闭相机及正在占用摄像头的视频会议软件。若 Windows 询问摄像头权限，由你允许所需访问。

在此文件夹打开终端，可依次尝试：

```bat
02_start_camera.cmd --camera 1
02_start_camera.cmd --backend msmf
02_start_camera.cmd --backend dshow
```

只检查摄像头、不加载模型：

```bat
02_start_camera.cmd --preview
02_start_camera.cmd --probe
```

## 录制与验收

```bat
02_start_camera.cmd --record
```

录像保存在 `runs/camera_preview.mp4`，仅包含带标注的摄像头画面。课程演示应由本人实际操作，并额外录下桌面上的光标、点击和滚动效果。动作日志在 `runs/live_events.jsonl`，运行摘要在 `runs/live.json`。

逐帧日志的 `landmarks.points` 记录当前选中手的全部 21 个关键点，每个点包含编号、名称、`normalized` 图像坐标、`pixel` 像素坐标（x/y）和 `world` 三维坐标（米）。图像坐标原点在左上角，x 向右、y 向下；normalized 的 z 是模型相对深度，不是米。world 坐标原点是模型估计的手部几何中心，不能当作相机绝对距离。`mirrored` 标记当前帧是否已镜像，像素坐标对应实际送入识别的画面；`handedness` 保存模型给出的左右手标签和分数。食指编号为 5–8，中指为 9–12，角度使用的点组见 `angle_landmarks`。未匹配到有效手部关键点时 `landmarks` 为 null，不复用上一帧数据。日志逐帧刷新，预览状态也会记录；`suggested_actions` 是建议动作，`executed_actions` 是该帧成功调用系统接口的动作。

`button_signal` 记录原始两指差值、中立基线、校正后差值及每根手指相对基线的弯曲增量。`button_thresholds.source` 标记当前使用差值还是独立角度模式，并保存本次门槛；未完成中立校准时信号为 null。

双击 `interaction_lab.html` 打开测试页面，按页面提示测移动、点击、滚动和静止误触。详细录制顺序见 `DEMO_GUIDE.md`。另一台电脑的帧率、摄像头效果和交互成功率尚未实测，不能直接沿用训练电脑的速度。

## 依赖与来源

CPU 安装使用 PyTorch 官方包源 https://download.pytorch.org/whl/cpu ，固定 PyTorch 2.11.0、torchvision 0.26.0 与 Ultralytics 8.4.96。模型与数据的来源见 `THIRD_PARTY_NOTICES.md`，所附权重校验值见 `client_manifest.json`。
