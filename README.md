# 指间控 Gesture Mouse

《深度学习实践》进阶题项目。使用普通摄像头探索手势鼠标控制。当前主线（2026-12-19 定稿）是全链路自训练模型的手势鼠标：从随机初始化训练的手部 21 点关节点模型（presence_xl）+ 因果 TCN 指尖动作序列小模型 + FingerMouse 状态机 + 集成 Tk 演示面板，推理阶段完全不调用 MediaPipe。最终模型权重在 `models/hand_keypoint_gesture/`，课程大作业报告见 `report/PB24000230+周鑫博+基于目标检测的手势操控.pdf`，详细说明见[自训练骨架手势鼠标说明](docs/SELF_KEYPOINT_MOUSE_README.md)。下方版本记录保留各阶段实验与 MediaPipe / YOLO 基线。

代码仓库：https://github.com/zxb3/gesture-mouse

2026-12-19 最终版自训练关键点手势鼠标与实验报告（右键改为握拳）：

- 关键点模型 `models/hand_keypoint_gesture/presence_xl.pt`：288×288 输入、137.6 万参数，从随机初始化训练，采用标注手框裁剪 + log-uniform 尺度抖动 + 目标域 MediaPipe 教师伪标签蒸馏（8 轮续训）。目标手势留出集（round_03）整帧 PCK@0.2 97.96% / PCK@0.1 95.55% / 指尖 94.67%；IPN 留出整帧 89.96% / 自裁剪 ×2.2 92.70%；FreiHAND 官方 3,960 图 80.56%（接近教师 MediaPipe 81.75%）。完整对照见报告第 5 节及 `models/hand_keypoint_gesture/eval_summary.json`。
- 动作序列小模型 `models/hand_keypoint_gesture/seq_model.joblib`：最近 16 帧 × 32 维关节几何特征 → 3 层因果 1D 卷积（48 通道，膨胀 1/2/4，约 1.9 万参数，0.93 ms/帧）→ neutral / left_click / right_click / other。右键定义为握拳（四指 PIP 关节角 110°/150° 滞回自动打标，round_04/05 补录），round_05 留出准确率 99.18%、macro-F1 0.9922，right_click F1 1.000。
- 推理与演示：`demo_gesture_panel.py` 集成摄像头预览与交互面板（1340×800，左/右目标卡片、双色画板：左键绿色线 / 握拳右键橙色线、拖拽滑块；Space 启停鼠标、R 重置、Esc 退出），`demo_selfkeypoint_mouse.py` 仅摄像头窗口，`serve_hand_keypoint_preview.py` 浏览器骨架预览。默认参数：两阶段自裁剪 ×2.2、自适应 EMA（基准 0.4）、presence 0.999、3 帧概率平滑、点击态概率滞回、按下 120 ms / 释放 150 ms；CPU 实测约 17–19 帧/秒。
- 报告与提交：`report/PB24000230+周鑫博+基于目标检测的手势操控.pdf`（另附同名 `.docx` 与 Markdown 源文件、`report/figures/` 图）；演示视频 `report/PB24000230+周鑫博+基于目标检测的手势操控.mp4`（32.75 s、1340×832@60 fps，由 1920×1080 录屏裁剪到演示窗口并去掉静音音轨：食指弯画绿线、握拳画橙线、左右目标卡片各 3 次点击、滑块 50%→3%→92%→61%、手移出画面暂停）。

```powershell
# 环境：D:\Conda\envs\gesture-mouse（或按 requirements/requirements-windows.txt 安装）
# 集成演示窗口（摄像头 + 双色画板 + 左右键目标 + 滑块）
python demo_gesture_panel.py --output runs/gesture_demo/demo
# 无摄像头自测面板交互逻辑
python demo_gesture_panel.py --selftest --output runs/gesture_demo/selftest
# 备用 MediaPipe 基线（右键=中指单独弯）与自训练关键点独立预览
python experiments/finger_ml/demo_finger_ml_mouse.py --mouse --output runs/finger_ml/live_demo
python serve_hand_keypoint_preview.py
```

2026-12-05 完成 MediaPipe 骨架时序模型复训。相同规模 TCN 的三个种子对照中，原顺序组平均 macro-F1 为 72.28%，乱序组为 65.82%。权重、运行命令和关节角度对照见[关节点实验说明](experiments/landmarks/LANDMARK_README.md)。

FreiHAND 独立关节监督试验已完成：单指点击 F1 从 42.86% 增到 48.15%，但整体 macro-F1 从 70.62% 略降到 69.87%，保留旧版作为推荐基线。新实验权重、完整对照与局限见 [FreiHAND 试验说明](experiments/freihand/FREIHAND_README.md)。

另有一条不依赖 MediaPipe 的手部关节点定位实验：模型从随机初始化训练，接入了 IPN 伪标注和 FreiHAND 投影关节标注。最新权重、摄像头预览命令及外部评测见[手部关节点模型说明](docs/HAND_KEYPOINT_README.md)。该分支最初只输出骨架，后续已接入动作分类与鼠标控制（见上方 2026-12-19 条目）。

2026-12-16 新增手指弯曲分类手势鼠标演示：MediaPipe 预训练 21 点 → 自设计几何特征（32 维 + 10 帧时序统计）→ 三轮个人校准录屏训练随机森林/逻辑回归（留出集 99.6% / 99.1%，macro-F1 0.993 / 0.987）→ 复用 `FingerMouse` 状态机控制鼠标。实时预览与鼠标入口、数据集偏差分析和对比实验见[手指分类演示说明](docs/FINGER_ML_README.md)。

不采集新视频的数据路线：[扩充现有 IPN 训练视频的关节伪标注](experiments/pose/POSE_DATA_EXPANSION.md)。完整数据在本地 `data/ipn_pose_expanded_20261201/`，可打开 `preview/index.html` 抽查图片、骨架及原动作类别。本轮仅整理数据，未启动新模型训练。

2026-12-01 新增真实鼠标动作的数据流程：[采集工具下载](downloads/gesture_mouse_capture.zip?raw=true) · [前置摄像头采集与复核](experiments/mouse_data/MOUSE_CAPTURE_QUICKSTART.md) · [伪标注、骨架微调与 TCN 训练](experiments/mouse_data/MOUSE_DATA_README.md)。按单指左键／双指右键采集，MediaPipe 仅辅助标注，学生模型输入使用自己的 YOLO 预测；当前待目标电脑采集，尚无这批新数据的准确率结果。

项目新增了“单指点击左键、双指点击右键”的动作识别实验。整图、手部裁剪、检测框信息融合等 RGB 对照已完成；后两组将同一验证集的时序模型 macro-F1 从 17.78% 提高到 39.25%、44.02%，但点击 F1 仍低。实验权重、训练记录和对照图见 [RGB 分支说明](experiments/rgb_model/RGB_README.md)。下方下载客户端、报告及已有 YOLO 指标属于上一阶段基线。

2026-11-30 新增“预训练关节点定位＋自训练动作网络”对照，mean、TCN 均完成 50 轮。关节点＋TCN 在同一验证集上达到 accuracy 81.24%、macro-F1 73.15%，单／双指点击 F1 为 61.54%／54.79%。实验权重和新摄像头预览入口见 [关节点分支说明](experiments/landmarks/LANDMARK_README.md)。关节点模型使用预训练 MediaPipe，动作分类器自行训练；真实连续操作效果尚未验证。

YOLO-Pose＋二维 TCN 已完成公开数据微调和训练场景适配：同一验证集 macro-F1 从 59.28% 提高到 **70.62%**，accuracy 为 **75.03%**，单／双指点击 F1 为 **42.86%／62.07%**。两版权重、无需 MediaPipe 的摄像头预览入口和完整记录见 [YOLO-Pose 分支说明](experiments/pose/YOLO_POSE_README.md)。原训练人物的伪标注用于适配，原来的 7 组动作验证人物不参与姿态微调。

旧版基线下载：[Windows 摄像头客户端](downloads/gesture_mouse_client.zip?raw=true) · [项目报告](docs/gesture_mouse_report.pdf)。该客户端使用 YOLO11n＋MediaPipe 和原食指／中指按键规则，仓库内 `models/best_416.pt` 属于该基线。MediaPipe＋TCN 的识别预览按关节点实验说明运行。

## 已完成的实验

两组均在 RTX 5090 上完成 45 轮训练。训练/验证/测试为 3000/600/600 张，人物不重叠。先按验证 mAP50-95 选择 416 部署配置，再评估测试集。

| 输入尺寸 | 测试 Precision | 测试 Recall | 测试 mAP50 | 测试 mAP50-95 | Windows CPU 图片 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 416 | 97.94% | 95.76% | 98.59% | 82.91% | 63.06 |
| 320 | 95.30% | 95.84% | 98.17% | 80.62% | 82.19 |

测速硬件为 Ultra 7 265K，使用 CPU、4 个 PyTorch 线程、相同 200 张图片，预热模型及文件缓存。上述 FPS 只衡量 YOLO 图片推理，不包含新加入的手部关键点、摄像头、显示与鼠标调用，不能代表新版客户端端到端速度。原基线的 12 项检查曾在 Windows 与服务器通过；新版检查与实测记录见 `artifacts/finger_validation.json`。

完整数据与原始记录见 `artifacts/experiments.json`，报告见 `docs/gesture_mouse_report.pdf`。本人实机成功率与演示视频仍需补齐。

## 手势与启动

| 操作姿态 | 动作 |
| --- | --- |
| 食指、中指伸直，拇指展开；移动手掌 | 确认中立姿态 200 ms 后，以手腕和四个掌指关节的均值控制光标 |
| 食指弯下／伸直，中指保持伸直 | 左键按下／释放；弯伸一次即单击，保持弯曲移动即可拖拽 |
| 中指弯下／伸直，食指保持伸直 | 右键按下／释放 |
| 食指连续弯伸两次 | 正常双击，间隔由操作系统双击设置决定 |
| 两指伸直、无按键按下时，拇指收向食指根部 | 确认 180 ms 后进入滚动模式，上下移动手掌滚动；拇指展开 180 ms 返回移动 |
| 两指同时弯曲／丢失手部或关键点 | 释放按键并停止；恢复前需要重新确认中立姿态 |

掌心朝向摄像头，让关节可见；不要求像实体鼠标一样把手平放桌面。无名指、小指自然放松。张掌现在属于可操作姿态，不再承担暂停功能。默认按键使用两指弯曲增量的差值：自然伸直校准后，食指相对中指多弯 20° 按下左键，中指相对食指多弯 20° 按下右键；恢复到对应方向的 8° 以内松开。按下确认 70 ms、释放确认 50 ms，主动手指还需比基线弯曲至少 10°。中立确认使用内角 ≥140°，两指同时内角 ≤130° 时释放并停止。确认与平滑按时间计算。可用 `--button-source angles` 切回独立角度判定；阈值属于初始设置，需用个人摄像头校准。

点击起始阶段短暂吸收掌部抖动，之后允许拖拽。退出滚动或重新入镜时以当前手掌重新建立移动起点，保持光标原位置；接近摄像头边缘时可抬手离开画面，再从中间重新入镜。

新版默认 `--control fingers`，YOLO 的五个类别用于定位和跟踪，类别名称不直接触发点击；MediaPipe 使用上游预训练的 21 点模型，未进行本项目微调。旧静态手势基线可通过 `--control gestures` 复现，其 `one/ok/peace/palm` 映射只适用于该基线。检测 mAP 不代表弯指点击准确率。

启动时只预览；传入 `--mouse` 后，按空格启用或暂停鼠标控制。Esc/Q 或关闭窗口退出。鼠标移到主屏角落可触发 PyAutoGUI 紧急暂停。

```powershell
Set-Location D:\Code\dl\final_lab\gesture_mouse
python -m pip install -r requirements/requirements-windows.txt
python scripts/doctor.py --client
python client/camera_preview.py --camera 0 --probe
python client/demo.py --weights models/best_416.pt --imgsz 416 --device cpu --camera 0 --mouse --metrics runs/live.json --events runs/live_events.jsonl --record runs/camera_preview.mp4
```

输入尺寸使用 `artifacts/experiments.json` 中 `selection.selected.imgsz` 的值。Android 手机可以通过 Windows 连接摄像头或 DroidCam 等提供虚拟摄像头，也支持手机软件提供的 HTTP MJPEG/RTSP 地址。先用 Windows 相机确认画面，随后关闭相机以释放设备。摄像头 0 不可用时尝试 `--camera 1`、`--camera-backend msmf` 或 `--camera-backend dshow`；使用视频流时换成 `--stream '完整地址'`。画面已经镜像时加 `--no-mirror`。

`--record` 只录制摄像头预览。课程提交视频还应录下桌面操作效果，详见 [演示指南](docs/DEMO_GUIDE.md)。

## 换电脑使用内置摄像头

轻量客户端位于 `output/gesture_mouse_client.zip`，包含 YOLO 权重、手部关键点模型与运行代码。复制到另一台 Windows 电脑并完整解压，安装 64 位 Python 3.11-3.13，先双击 `client/01_setup_windows.cmd` 联网安装 CPU 依赖，再双击 `client/02_start_camera.cmd`。默认摄像头为 0，按空格才启用鼠标。已安装旧客户端时也需要重新运行安装脚本以补齐依赖。

无需迁移训练环境、数据集或连接 SSH。详细步骤见 [新电脑客户端说明](client/CLIENT_README.md)。新电脑的摄像头效果与速度需实测；本报告中的 Ultra 7 265K 测速结果仅属于原电脑。使用 `python client/package_client.py` 可重新生成客户端包。

## 数据来源与划分

使用 [HaGRID](https://github.com/hukenovs/hagrid) 的 [cj-mills 30k / 384p 缩小版](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)，固定版本 `40b00da827c57b98efb5bc73f5abf49307c713d4`，数据卡许可为 CC-BY-SA-4.0。

保留四种控制手势，其余所有有框姿态映射为 `no_gesture`，它不等于无人背景图。多手图像保留全部框，因此框数不严格均衡。对 `seed=42` 和 `user_id` 计算 SHA-256，按人物近似 80% / 10% / 10% 划分，再按集合和主要手势抽样。同一个人不会出现在不同集合。

| 集合 | 每类图片 | 图片总数 | 标注框总数 | 人物数 |
| --- | ---: | ---: | ---: | ---: |
| train | 600 | 3000 | 3672 | 1661 |
| val | 120 | 600 | 733 | 296 |
| test | 120 | 600 | 734 | 275 |

`dataset_summary.json` 记录统计，`manifest.jsonl` 可复核人物隔离，`source.json` 固定来源版本与压缩包 SHA-256。转换拒绝无效框、缺失人物 ID 和不一致标注。Python 3.10 与 3.13 均受支持。

## 服务器复现

服务器目录为 `107-ustc:~/dl/final_lab/gesture_mouse`。登录节点没有可直接使用的 GPU，需要 Slurm 分配。项目独立 venv 继承已有 CUDA/PyTorch 环境，新增包不会修改原实验环境。

```bash
cd ~/dl/final_lab/gesture_mouse
~/miniconda3/envs/ai/bin/python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements/requirements-server.txt
mkdir -p logs .ultralytics/Ultralytics
python experiments/server/fetch_hagrid.py --size 30k --revision 40b00da827c57b98efb5bc73f5abf49307c713d4 --prepare
```

准备数据只运行一次，已有输出目录不会覆盖。网络受限时可设置 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`。已有 ZIP 和来源记录时加 `--offline`，避免重新访问 Hub API。可选更大的数据池，但这会改变抽样，不能与本次结果混用。

首次训练前，在联网环境下载 `yolo11n.pt` 和 `yolo26n.pt`，放入服务器项目目录。后者仅供框架 AMP 自检，实际手势网络为 YOLO11n。

```python
from ultralytics.utils.downloads import attempt_download_asset
attempt_download_asset('yolo11n.pt')
attempt_download_asset('yolo26n.pt')
```

提交两组训练及依赖评估：

```bash
train_job=$(sbatch --parsable scripts/train.slurm)
sbatch --dependency=afterok:$train_job scripts/evaluate.slurm
squeue -u "$USER"
```

Slurm 的分区、account 和 QoS 沿用本账户已有配置，其他集群需要对应修改。每组申请一张 RTX 5090、4 个 CPU、16 GB 内存。设置为 45 epochs 上限、batch=16、seed=42、AdamW、lr0=0.001、余弦调度、weight_decay=0.0005、patience=15、末 10 轮关闭 Mosaic。两组只改变输入尺寸（416 / 320）。

每组先生成验证结果，`experiments/server/select_model.py` 按验证 mAP50-95 固定部署配置，之后评估测试集。已有训练、评估或选型输出会停止执行以避免误用；新实验应使用新名称。中断恢复使用 `experiments/server/train.py train --resume --model .../last.pt --data ... --name 原名称`。

## 同步与本地测速

服务器评估完成后，在 Windows 运行：

```powershell
.\scripts\sync_results.ps1
python experiments/server/benchmark.py --weights models/best_416.pt --images data/gesture_yolo/images/test --imgsz 416 --device cpu --output runs/windows_416.json
python experiments/server/benchmark.py --weights models/best_320.pt --images data/gesture_yolo/images/test --imgsz 320 --device cpu --output runs/windows_320.json
```

两次使用相同的按文件名排序的 200 张测试图片、4 个 PyTorch 线程、batch=1，并预热 10 张。`prediction_ms` 记录预热后的平均、中位和 P95 耗时；`pipeline_fps` 另含图片解码，不包含摄像头、显示和系统鼠标调用。

也可以使用同一段本地视频测试视频读取路径：

```powershell
python client/demo.py --weights models/best_416.pt --video test.mp4 --headless --imgsz 416 --metrics runs/video_416.json
python client/demo.py --weights models/best_320.pt --video test.mp4 --headless --imgsz 320 --metrics runs/video_320.json
```

视频测速包含首帧初始化，与预热后的图片测速口径不同。`suggested_actions` 是建议次数，`executed_actions` 是成功向系统发送的次数，均不能自动视为交互成功率。

## 报告与提交

训练目录保存 `args.yaml`、`results.csv`、`environment.json`、曲线、混淆矩阵、权重及验证/测试 `metrics.json`。

```powershell
python experiments/server/qualitative.py --weights models/best_416.pt --imgsz 416
python experiments/server/collect_results.py
python -m pip install -r requirements/requirements-report.txt
python build_report.py --author '姓名' --student-id '学号' --git-url '仓库链接'
python package_submission.py
```

可视化也使用选中的输入尺寸。PDF 位于 `output/pdf/gesture_mouse_report.pdf`，提交 ZIP 位于 `output/gesture_mouse_submission.zip`。报告脚本使用 Windows SimSun 与 SimHei 字体，其他系统需配置字体路径。交互成功率、误触次数和本人视频按 [演示指南](docs/DEMO_GUIDE.md) 实测，未测记录保持空白。最终文件按课程要求命名为“学号+姓名+选题题目”。

主要入口：数据下载和转换 `experiments/server/fetch_hagrid.py`、`experiments/server/prepare.py`；训练评估 `experiments/server/train.py`；跟踪与控制 `client/control.py`、`client/demo.py`；测速和样例 `experiments/server/benchmark.py`、`experiments/server/qualitative.py`；证据汇总、报告和打包 `experiments/server/collect_results.py`、`build_report.py`、`package_submission.py`。上游引用见 [来源说明](docs/THIRD_PARTY_NOTICES.md)。

## 仓库结构

根目录只保留最终主线的本地入口：关键点与动作序列模型训练、状态机与集成演示面板、报告与打包。数据下载与转换、检测训练与评估、选型、测速和证据汇总在 `experiments/server/`；Windows 客户端在 `client/`；Slurm 与集群脚本在 `scripts/`；依赖清单在 `requirements/`；说明文档在 `docs/`；已训练权重在 `models/`（部署权重 `models/best_416.pt`，对照权重 `models/best_320.pt`）。各阶段未进入最终主线的尝试脚本（RGB 分支、关节点分支、YOLO-Pose、FreiHAND、鼠标数据、关键点变体）连同其 Slurm/CMD 提交脚本和分支说明归档在 `experiments/`，被模型卡校验的共享模块集中在 `experiments/legacy_pipeline/`，索引与使用约定见 [归档说明](experiments/README.md)。归档只调整路径，未重新运行实验，`artifacts/` 中的历史快照保持原始路径。

## 自动检查

不加载真实检测器，不操作系统鼠标或真实摄像头：

```powershell
python -m unittest discover -s tests -v
```

覆盖目录/ZIP 转换一致性、人物隔离、无效标注、点击预备与防连发、跟踪、视频解码、录像与日志、离线校验以及验证集选型。合成检查不能证明真实识别效果；检测效果以固定测试集结果为准，交互效果需另外实测。
