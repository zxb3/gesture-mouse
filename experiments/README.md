# experiments/ 归档实验脚本

本目录保存各阶段未进入最终主线的尝试脚本、对应的 Slurm/CMD 提交脚本与分支说明。最终主线（数据下载与转换、presence_xl 关键点模型、动作序列小模型、FingerMouse 状态机、集成演示面板、报告与打包）以及被这些入口导入的共享模块和已训练权重仍位于仓库根目录。

| 目录 | 内容 | 分支说明 |
| --- | --- | --- |
| `rgb_model/` | 整图／手部裁剪 RGB 时序对照、裁剪与几何消融、服务器上传与预览打包 | [RGB_README.md](rgb_model/RGB_README.md) |
| `landmarks/` | 预训练关节点 + TCN／mean 对照、MediaPipe 消融 | [LANDMARK_README.md](landmarks/LANDMARK_README.md) |
| `pose/` | YOLO-Pose + 二维 TCN、训练场景适配、IPN 关节伪标注扩充、摄像头姿态微调 | [YOLO_POSE_README.md](pose/YOLO_POSE_README.md)、[POSE_DATA_EXPANSION.md](pose/POSE_DATA_EXPANSION.md) |
| `freihand/` | FreiHAND 独立关节监督试验 | [FREIHAND_README.md](freihand/FREIHAND_README.md) |
| `mouse_data/` | 真实鼠标动作数据流程的模型训练、复核与采集包打包 | [MOUSE_DATA_README.md](mouse_data/MOUSE_DATA_README.md) |
| `keypoint_variants/` | 关键点模型宽度变体、高斯热图变体与姿态误差审计 | 无（记录见 `artifacts/ipn/`） |

使用约定：

- 每个脚本在文件头用两行 `sys.path` 声明把仓库根目录加入模块搜索路径，因此 `ipn_data.py`、`rgb_model.py`、`landmark_features.py` 等共享模块仍留在根目录，不需要复制。
- 脚本内的 `Path(__file__).resolve().parents[2]` 即仓库根目录，权重、数据与 `runs/` 输出路径相对根目录解析；Slurm 脚本同样改为 `experiments/<主题>/…` 路径，提交目录仍是仓库根目录。
- 本次归档只调整路径，没有重新运行任何实验；`artifacts/` 中的历史快照、提交记录与校验值保持当时的文件名与路径。

因分发或溯源原因保留在根目录的相关文件：

- `extract_yolo_pose.py`、`yolo_pose_features.py`：模型卡记录了 `extract_code_sha256`、`adapter_code_sha256`，由根目录的 `demo_yolo_pose.py` 校验，移动并改写会破坏该校验；`demo_yolo_pose.py` 本身也被 `tests/test_pose_preview_runtime.py` 直接导入。
- `train_mouse.py`：鼠标动作模型卡记录了 `model_code_sha256`，由 `experiments/mouse_data/demo_mouse_model.py` 校验。
- `start_mouse_capture.cmd`、`MOUSE_CAPTURE_QUICKSTART.md`：随 `downloads/gesture_mouse_capture.zip` 扁平分发；采集包由 `python experiments/mouse_data/package_mouse_capture.py` 重新生成。
- `package_client.py`、`setup_client.py`、`run_client.py`、`01_setup_windows.cmd`、`02_start_camera.cmd`、`CLIENT_README.md`：随 `downloads/gesture_mouse_client.zip` 扁平分发。
