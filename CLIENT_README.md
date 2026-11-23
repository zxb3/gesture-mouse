# 指间控客户端

建议项目名称：**指间控 基于视觉手势识别的鼠标交互系统**。

该包用于另一台 Windows 电脑，使用内置前置摄像头和 CPU 推理。训练好的 416 模型已包含，无需连接训练服务器或重新训练。没有包含 Python 和依赖包，首次安装需要联网。新电脑的实际帧率需在该电脑上测量。

## 首次运行

1. 安装 64 位 Python 3.11、3.12 或 3.13，安装程序来自 https://www.python.org/downloads/windows/ 。安装时启用 Python Launcher 或加入 PATH。
2. 将 ZIP 完整解压到普通文件夹，例如 `D:\gesture_mouse_client`，不要直接在压缩包窗口里运行。
3. 双击 `01_setup_windows.cmd`。它只在当前文件夹建立 `.venv`，安装 CPU 版 PyTorch 和客户端依赖。窗口显示 `Setup complete` 后按任意键关闭。
4. 双击 `02_start_camera.cmd`，默认打开摄像头 0。先确认画面和手势识别，再按空格启用鼠标控制。

程序启动时只预览。单指移动，先单指再 OK 单击，V 字上下移动滚动，张掌停止。再次按空格暂停，Esc/Q 退出。把物理鼠标移到主屏角落可紧急暂停。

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

双击 `interaction_lab.html` 打开测试页面，按页面提示测移动、点击、滚动和静止误触。详细录制顺序见 `DEMO_GUIDE.md`。另一台电脑的帧率、摄像头效果和交互成功率尚未实测，不能直接沿用训练电脑的速度。

## 依赖与来源

CPU 安装使用 PyTorch 官方包源 https://download.pytorch.org/whl/cpu ，固定 PyTorch 2.11.0、torchvision 0.26.0 与 Ultralytics 8.4.96。模型与数据的来源见 `THIRD_PARTY_NOTICES.md`，所附权重校验值见 `client_manifest.json`。
