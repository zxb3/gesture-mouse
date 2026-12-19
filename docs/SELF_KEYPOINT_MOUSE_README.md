# 自训练骨架模型驱动的手势鼠标（不用 MediaPipe 推理）

把原先 `experiments/finger_ml/demo_finger_ml_mouse.py` 里的 MediaPipe 关键点前端替换成自训练的手部关节点模型（目标域蒸馏版 `presence_xl`），实现推理阶段完全不调用 MediaPipe 的手指状态鼠标控制：

    自训练 keypoint 模型（presence_xl，288px）→ 两阶段自裁剪 ×2.2 + 自适应 EMA → 21 点 2D 像素坐标
    → 归一化 21×3（z=0）→ 32 维关节几何特征
    → 16 帧滑动窗口（16×32）→ 因果 TCN 序列小模型 → neutral / left_click / right_click / other
    → 映射为虚拟角度 → 复用 FingerMouse 状态机 → 鼠标事件

## 模型文件（`models/hand_keypoint_gesture/`）

- `presence_xl.pt`：关键点模型（288×288 输入，137.6 万参数，stride 4，21 点热图 + presence 分支）。从随机初始化训练，采用标注手框裁剪 + log-uniform 尺度抖动 + 目标域 MediaPipe 教师蒸馏；当前权重为蒸馏后继续训练 8 轮的最优 checkpoint（best epoch 5，sha256 `0ebd78f6…401cf`）。
- `seq_model.joblib`：当前默认的指尖动作序列小模型（见 `seq_model.json`）。用关键点模型在校准录屏上的自身预测训练：输入最近 16 帧的 32 维关节几何特征，3 层因果 1D 卷积（48 通道，膨胀 1/2/4）输出四类动作概率，约 1.9 万参数、单帧推理 0.93 ms。手势标签由 MediaPipe 教师点的 PIP 关节角按 110°/150° 滞回规则自动生成（见 `train_selfkeypoint_sequence.py` 的 `finger_action_labels`）：食指弯且中指直 → left_click；四指（食/中/无名/小指）全部弯曲 → right_click（握拳）；食指+中指同时弯但未四指全弯 → other；两指均未弯 → neutral；其余过渡帧或旧“仅中指弯”帧忽略。
- `metrics.json`、`eval_summary.json`：关键点模型训练历史与评测协议对比；`model_card.json`：校验和、默认推理参数与主要指标；`README.md`：模型目录说明。
- `models/finger_ml_mediapipe/`：旧版 MediaPipe + 几何特征 + 随机森林基线（右键=中指单独弯，推理依赖 MediaPipe），仅作对照。

## 文件与命令

```powershell
# 重训动作序列小模型（约 3 分钟 CPU：对 5 轮校准录屏做关键点推理 + TCN 训练；需要本地录屏）
python train_selfkeypoint_sequence.py

# 浏览器实时预览（骨架；默认已指向 models/ 下的模型与推荐参数）
python serve_hand_keypoint_preview.py

# 自训练模型驱动鼠标：仅摄像头窗口（实时；按 Space 启用鼠标）
python demo_selfkeypoint_mouse.py --mouse --output runs/selfkeypoint_ml/live_demo

# 无鼠标回放验证
python demo_selfkeypoint_mouse.py --video runs/finger_calibration_20261205-182650/recordings/round_05/video.avi --output runs/selfkeypoint_ml/replay_test

# 集成演示窗口（摄像头 + 交互面板，见下节）
python demo_gesture_panel.py --output runs/gesture_demo/demo
```

`train_selfkeypoint_sequence.py` 默认读取 `runs/finger_calibration_20261205-182650/recordings/round_01..05`（本地校准录屏，未纳入 Git），按文件夹排序取最后一轮（round_05）作留出验证，输出覆盖 `models/hand_keypoint_gesture/seq_model.joblib` 与 `.json`。`--weights` 默认 `models/hand_keypoint_gesture/presence_xl.pt`，可用 `--output runs/selfkeypoint_ml/xxx.joblib` 写到其它位置。

默认参数：自裁剪 `--refine-factor 2.2`；关键点自适应 EMA（基准 `--smooth-alpha 0.4`，快速运动增益 `--smooth-speed-gain 0.5` / `--fast-pixels 30`，静止平滑、快速弯指跟得更紧）；presence 阈值覆盖 `--presence-threshold 0.999`；分类概率平滑 `--smooth-frames 3`；低置信度视为中立 `--min-confidence 0.45`；点击态概率滞回 `--hold-probability 0.30` / `--switch-margin 0.15`；按下确认 `--press-ms 120`、释放确认 `--release-ms 150`；`--threads 8`。相机画面是非镜像原始帧做推理、显示时水平翻转，因此送给光标控制器的掌心 x 坐标用 `1-x` 镜像，保证光标左右方向和显示一致。拇指门控沿用 `experiments/finger_ml/demo_finger_ml_mouse.py` 的修正（点击/中立态把拇指展开下限抬到 0.80，中立且真正收拢到 0.45 以下保留给滚动）。早期版本用 8 帧概率平滑 + 100/50ms 确认，手感切换明显偏慢；缩短平滑窗口、自适应 EMA、点击态滞回与释放确认加长后，切换更跟手且回放无抖动连点。

`train_selfkeypoint_gesture.py` 是历史备用脚本（仍按旧“中指单独弯=右键”标签训练随机森林 60 树，round_03 留出 acc 87.9% / macro-F1 0.849），当前握拳定义不再使用。

## 结果

- 关键点模型（目标手势留出 round_03，702 帧，整帧 288）：PCK@0.2 97.96%、PCK@0.1 95.55%、指尖 PCK@0.2 94.67%（蒸馏前基线 90.58 / 82.15 / 83.01）；自裁剪 ×2.2 为 97.81%。IPN 留出（4,532 帧）：整帧 89.96% / 裁剪×1.6 91.73% / 自裁剪×2.2 92.70%（PCK@0.2）。FreiHAND 官方 3,960 图：蒸馏阶段模型 raw 80.56%（PCK@0.1 62.43%、指尖 71.51%），接近教师 MediaPipe 的 81.75%（最终续训权重未单独重测 FreiHAND）。完整对照见 `report/PB24000230+周鑫博+基于目标检测的手势操控.pdf` 第 5.1 节。
- 动作序列小模型（`seq_model.joblib`，round_05 留出 486 帧）：准确率 99.18%、macro-F1 0.9922；各类 F1 neutral 0.9934 / left_click 0.9753 / right_click 1.000 / other 1.000；混淆矩阵（行=真值 neutral/left/right/other）：`[[302,2,0,0],[2,79,0,0],[0,0,70,0],[0,0,0,31]]`；单帧推理 0.93 ms。相比旧版 TCN（中指弯=右键，acc 92.69% / macro-F1 0.9222，right F1 0.792）和随机森林 60 树（87.9% / 0.849）明显更好。
- round_05 全片回放（977 帧，49.0 s，约 19.9 fps，默认参数）：预测 neutral 606 / left_click 163 / right_click 145 / other 63；产生 6 次按下/释放 = 3 左 + 3 右，两轮握拳阶段均正确触发右键，无多余点击（`runs/selfkeypoint_ml/replay_round_05_fist/`）。
- 早期版本（旧“中指弯=右键”定义）在 round_01 / round_03 上的回放记录保留在 `runs/selfkeypoint_ml/replay_round_01_final/`、`replay_round_03_final/`，仅用于旧手势协议对照。

## 集成演示窗口（摄像头 + 交互面板）

`demo_gesture_panel.py` 把摄像头骨架画面和原交互面板合并到同一个 Tk 窗口（1340×800）：左侧是放大的左键目标/右键目标卡片、画板、拖拽滑块，右侧是放大的摄像头实时画面（约 492×369）以及状态/置信度、presence、FPS、状态机状态、鼠标启停提示；操作说明和最近事件列表不再占画面（日志仍写入输出目录）。摄像头推理跑在后台线程（自训练关键点模型 + 序列小模型 + FingerMouse），主线程只处理 Tk 交互；摄像头画面与状态行使用常驻 Tk Label，避免拖拽滑块重绘画布时闪烁。鼠标仍是真实的系统光标，所有点击都落到同一个窗口里：画板双色画笔——食指弯（左键）画绿色线 `#42d392`，握拳（右键）画橙色线 `#ff9f43`；右键落在右键卡片计入计数，落在画板才画线。

窗口内快捷键：Space 启用/暂停鼠标控制、R 重置面板计数、Esc 退出整个演示（会释放按键、关闭摄像头与模型）。日志写入输出目录的 `events.jsonl`（面板交互）与 `camera_events.jsonl`（逐帧状态/动作）及 `summary.json`/`camera_metrics.json`。

双色画笔版实测（86 s / 1389 帧，约 16–17 fps，鼠标启用 1167 帧）：画板记录 18 条笔划（左键绿色长笔划与右键橙色笔划），系统实际执行点击 19 次（左键 6 次、右键 13 次），滑块拖拽与右键卡片计数正常。

演示视频：`report/PB24000230+周鑫博+基于目标检测的手势操控.mp4`（32.75 s、1340×832@60 fps，由 1920×1080 录屏裁剪到演示窗口 1.6–34.35 s 并去掉静音音轨），画面依次为食指弯画绿色线（47 点）、握拳画橙色线（53 点）、左/右目标卡片各 3 次点击、滑块 50%→3%→92%→61%、按 Space 暂停并移出手掌（显示未检测到手部 0.00 / 鼠标已暂停）。

```powershell
python demo_gesture_panel.py --output runs/gesture_demo/demo
# 无摄像头自测面板交互逻辑（仍需模型文件，验证默认路径与事件计数）
python demo_gesture_panel.py --selftest --output runs/gesture_demo/selftest
```

## 局限

- 自训练关键点模型只输出 2D 坐标（无 z），关键点在快速弯指起始约 0.2–0.4 秒内仍可能滞后；个别帧的指尖跳变由自适应 EMA 与两阶段自裁剪缓解。
- 分类器依赖当前用户校准录屏（MediaPipe 教师角度滞回规则生成的标签）；换人/换环境需重新录制并运行 `train_selfkeypoint_sequence.py`。录屏数据位于本地 `runs/finger_calibration_20261205-182650/recordings/`，未纳入 Git。
- presence 门控阈值仍饱和，实时用 0.999 覆盖；空背景偶发误检时建议用 Space 控制启停并在手入镜后再开启。
- 推理链路本身不引用 MediaPipe：`demo_selfkeypoint_mouse.py` / `demo_gesture_panel.py` 只加载 PyTorch 关键点模型 + joblib 序列模型。
