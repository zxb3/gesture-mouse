# 手指弯曲分类手势鼠标（关键点几何特征 + 传统机器学习）

面向“食指单独弯 / 中指单独弯 / 双指弯”这套个人鼠标手势：用预训练 MediaPipe 21 点做前端，自己设计手指几何特征，用个人三轮校准录屏训练随机森林 / 逻辑回归做四分类，再复用 `FingerMouse` 状态机操控鼠标。不需要自训练关节点模型，也不需要通用手势数据集。

> 本说明是最终自训练方案之前的对照基线（右键=中指单独弯，推理仍依赖 MediaPipe）。最终方案（右键=握拳、推理全链路无 MediaPipe）见 [docs/SELF_KEYPOINT_MOUSE_README.md](docs/SELF_KEYPOINT_MOUSE_README.md)，模型在 `models/hand_keypoint_gesture/`。

## 为什么选这条路线

同一批数据上做过几条对照（细节见各 README 与实验记录）：

- 自训练关节点：`presence_wide` → 裁剪+尺度抖动 `presence_xl`（288px，1.38M 参数），IPN 留出 PCK@0.2 从 82.7% 提到 90–92%，自裁剪两阶段 91%+，FreiHAND 整帧 78.7%。但 IPN/FreiHAND 里“食指单独弯、中指伸直”只有约 0.8% / 1.5%（FreiHAND 66% 是四指全伸），IPN 的 left_click 实际是“食指伸直、中指弯”的指向式手型，和本项目定义的相对弯曲手势不一致，所以在真实鼠标手势上效果差；补齐需要自录目标手势 + 重训。
- 传统图形学：肤色分割 + 时序背景差分 + 骨架/凸包指尖检测，宿舍场景手叠脸、过曝、暖色背景导致掩膜粘连，伸直指数完全一致率 17%，且 2D 轮廓拿不到弯指关节角。
- 图像手工特征分类：手部对齐裁剪的 HOG / 24×24 像素 + 线性 SVM、RBF-SVM、随机森林、HistGBDT、逻辑回归，同会话随机划分 97.8–99.5%，跨会话（round_01+02 → round_03）全部退化到多数类（54.9%，macro-F1 0.177）。
- 关键点几何特征 + 浅层分类器：留出 round_03 达到 99%+（见下表），CPU 实时 20–27 帧/秒，故选型为它。

## 方法

1. 关键点：`models/hand_landmarker.task`（MediaPipe HandLandmarker 预训练，本机 CPU 约 25–35 帧/秒）。
2. 特征（`finger_ml_features.py`）：32 维逐帧特征 —— 5 指的 PIP/DIP 关节角、指尖-指根距离（按手掌尺度归一）、弯曲比（指尖-指根直线距离/指节总长）、指间角差与弯曲差（重点含食指−中指相对量）、手腕/掌指位置、手掌尺度与朝向；再拼最近 10 帧的均值、方差和首尾差分，共 102 维。
3. 个人校准数据：`runs/finger_calibration_20261205-182650/recordings/round_01..03`（640×480，各约 1440 帧）。逐帧标签由 `train_finger_calibration.intervals()` 对 MediaPipe 食指/中指 PIP 角度做 110°/150° 滞回得到，四类 `neutral / left_click / right_click / other`，剔除 transition/unknown，共 4028 个有效帧（4028 = 1367 + 1321 + 1340）。
4. 分类器：随机森林（400 树，class_weight balanced）与逻辑回归（标准化 + balanced）。最终模型用三轮全部数据训练保存为 `models/finger_ml_mediapipe/model.joblib`；评估时用 round_01+02 训练、round_03 留出。
5. 控制：复用 `finger_control.FingerMouse` 的滞回、确认时长、拖拽、滚动、急停逻辑。分类状态映射为虚拟角度（中立 175/175、食指弯 100/175、中指弯 175/100、双指弯 100/100）喂给状态机；拇指展开量用真实几何量，仅在点击/中立状态把拇指展开下限抬到 0.80（避免右手中指弯曲时拇指展开天然变小 0.70 而把右键挡住），中立且拇指真正收拢（≤0.45）时保留原值以便进入滚动模式。

## 结果（IPN 无关，均为个人校准数据）

留出 round_03（训练 round_01+02，2688 帧 → 测试 1340 帧）：

| 模型 | 准确率 | macro-F1 | 各类 F1（neutral / left / right / other） |
| --- | ---: | ---: | --- |
| 随机森林 | 99.63% | 0.9931 | 1.000 / 1.000 / 0.990 / 0.983 |
| 逻辑回归 | 99.10% | 0.9872 | 0.996 / 0.995 / 0.981 / 0.976 |

对照：现有 `LandmarkGestureNet` TCN 在 79 个人工复核窗口上 macro-F1 0.457（窗口级协议不同，仅作量级参考）。留一法（RF）：留出 round_02 准确率 99.2% / macro-F1 0.988；留出 round_01 准确率 99.9%（该类 other 在训练集不存在，macro-F1 记为 0.749）。

实时预览（`experiments/finger_ml/serve_finger_ml_preview.py`）：MediaPipe + 特征 + 随机森林，CPU 约 20–27 帧/秒；实测举手伸直时输出 `neutral 0.94`，食指 173°、中指 172°。

回放验证（`experiments/finger_ml/demo_finger_ml_mouse.py --video ...`，无鼠标输入）：round_03 全片 1439 帧（约 57 秒）预测 neutral 801 / left 236 / right 256 / other 146，产生 move 1227 次、button_down 9 次、button_up 9 次——4 段左手势和 4 段右手势全部触发按下/释放，另有 1 次在双指弯过渡阶段（先弯一根手指）产生的短促右键；round_01 全片 1441 帧产生 button_down 16 次（左 10 / 右 6，协议为 9 左 6 右，多出 1 次左键为同样的过渡误触发，片尾仍停在 Left held）。明细见 `runs/finger_ml/replay_round_01/` 与 `replay_round_03/`。

## 使用

```powershell
# 依赖：mediapipe、opencv-python、numpy、scikit-learn、joblib；鼠标控制还需 pyautogui
python -m pip install scikit-learn joblib

# 1) 用三轮校准录屏训练分类器（默认输出 models/finger_ml_mediapipe/model.joblib 与 model.json）
python train_finger_calibration_ml.py

# 2) 浏览器实时预览（只显示，不碰鼠标）
python experiments/finger_ml/serve_finger_ml_preview.py --model models/finger_ml_mediapipe/model.joblib --port 8765

# 3) 鼠标控制（Space 启用/暂停，Esc/Q 退出，光标移到屏幕左上角触发 PyAutoGUI 急停）
python experiments/finger_ml/demo_finger_ml_mouse.py --mouse --output runs/finger_ml/live_demo

# 4) 无鼠标回放验证
python experiments/finger_ml/demo_finger_ml_mouse.py --video runs/finger_calibration_20261205-182650/recordings/round_03/video.avi --output runs/finger_ml/replay_test
```

手势约定（与 `FingerMouse` 一致）：两指伸直且拇指展开 → 确认中立后可移动光标（掌心位置映射屏幕）；食指弯 → 左键按下/按住拖拽；中指弯 → 右键；恢复到伸直 → 松开；两指同时弯 → 释放并停；两指伸直时拇指收拢 → 进入滚动模式。双击由系统按两次单击间隔判定。

## 局限

- 标签由 MediaPipe 角度规则自动生成，不是人工逐帧真值；分类器本质是在学习并平滑这套判决边界，上游 MediaPipe 在严重遮挡弯指时仍会出错；换人/换环境需要重新录一轮校准数据。
- 当前只覆盖 neutral / 食指弯 / 中指弯 / 双指弯；滚动手势的拇指阈值沿用旧状态机（阈值 0.45 未按你的手型重新标定）；其他手指单独弯曲需要另录数据并重新打标签。
- 回放中双指弯起始瞬间可能出现一次短促误触发（一根手指先弯），演示时手指尽量同步弯曲或可调大 `--press-ms`。
- 相关文件：`finger_ml_features.py`、`train_finger_calibration_ml.py`、`experiments/finger_ml/serve_finger_ml_preview.py`、`experiments/finger_ml/demo_finger_ml_mouse.py`、`models/finger_ml_mediapipe/`。
