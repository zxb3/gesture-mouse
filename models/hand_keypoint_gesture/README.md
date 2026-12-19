# 自训练关键点手势鼠标模型（最终版）

本目录是课程大作业的推理模型，运行时不需要 MediaPipe。训练脚本、数据集说明与完整实验见仓库根目录的 `docs/SELF_KEYPOINT_MOUSE_README.md` 与 `report/PB24000230+周鑫博+基于目标检测的手势操控.pdf`。

| 文件 | 说明 |
| --- | --- |
| `presence_xl.pt` | 从随机初始化训练的手部关节点模型（presence_xl，288×288 输入，137.6 万参数，输出 21 点热图与 presence 分数）。目标域 MediaPipe 蒸馏后继续训练 8 轮的最优权重（best epoch 5）。 |
| `seq_model.joblib` | 指尖动作序列小模型：输入最近 16 帧 × 32 维关节几何特征，3 层因果 1D 卷积（48 通道，膨胀 1/2/4），约 1.9 万参数，输出 neutral / left_click / right_click / other 四类概率。 |
| `seq_model.json` | 序列模型训练报告（round_05 留出集准确率 99.18%，macro-F1 0.9922）。 |
| `metrics.json` | 关键点模型 8 轮训练历史（损失、IPN 验证、目标域验证、presence 门控）。 |
| `eval_summary.json` | 关键点模型在 IPN 留出集与目标手势留出集上的整帧 / 裁剪 / 自裁剪精度对比。 |
| `model_card.json` | 校验和（sha256）、推理默认参数与主要指标。 |

## 直接运行

```powershell
# 集成演示窗口（自训练关键点 + 序列 TCN + 状态机；Space 启停鼠标、R 重置、Esc 退出）
python demo_gesture_panel.py --output runs/gesture_demo/demo
# 仅摄像头窗口
python demo_selfkeypoint_mouse.py --mouse --output runs/self_mouse/demo
# 骨架实时预览
python serve_hand_keypoint_preview.py --weights models/hand_keypoint_gesture/presence_xl.pt --refine-factor 2.2 --presence-threshold 0.999 --smooth-alpha 0.4
```

`demo_gesture_panel.py` 与 `demo_selfkeypoint_mouse.py` 的 `--weights`、`--classifier` 默认已指向本目录。手势定义：食指单独弯=左键（按住画绿色线/拖拽），握拳=右键（按住画橙色线/右键卡片），食指+中指弯=释放并停止，两指伸直=移动光标。

## 重新生成

```powershell
# 关键点模型训练（集群）：见 experiments/keypoint_variants/train_hand_presence_crop.py / experiments/keypoint_variants/train_hand_presence_crop_vm24.slurm
# 用关键点模型自身预测重训序列模型（需要本地校准录屏 runs/finger_calibration_20261205-182650/recordings）
python train_selfkeypoint_sequence.py --weights models/hand_keypoint_gesture/presence_xl.pt --output models/hand_keypoint_gesture/seq_model.joblib
```

## 关键指标

- 目标手势留出集（round_03，702 帧，整帧 288）：PCK@0.2 97.96%、PCK@0.1 95.55%、指尖 PCK@0.2 94.67%。
- IPN 留出集（4,532 帧）：整帧 89.96% / 自裁剪 ×2.2 92.70%（PCK@0.2）。
- 动作序列模型（round_05 留出，486 帧）：准确率 99.18%、macro-F1 0.9922（right_click F1 1.000）。
- 演示面板实测约 17–19 帧/秒（CPU，8 线程）。

## 局限

- 关键点模型只输出 2D 坐标；动作分类器基于当前用户的校准录屏训练，换人/换环境需要重录并重训。
- presence 分支在真实空背景上分数饱和，演示以 `--presence-threshold 0.999` 覆盖并用 Space 控制启停。
