# experiments/ 归档实验脚本

本目录保存数据与训练主线的服务器入口，以及各阶段未进入最终主线的尝试脚本、对应的 Slurm/CMD 提交脚本与分支说明。最终主线的本地入口（presence_xl 关键点模型、动作序列小模型、FingerMouse 状态机、集成演示面板、报告与打包）位于仓库根目录；Windows 客户端在 `client/`，Slurm 与集群脚本在 `scripts/`，依赖清单在 `requirements/`，说明文档在 `docs/`，已训练权重在 `models/`。

| 目录 | 内容 | 分支说明 |
| --- | --- | --- |
| `server/` | 数据下载与人物划分、检测训练与评估、验证集选型、测速、样例可视化、证据汇总 | 无（主线入口，见根目录 README） |
| `rgb_model/` | 整图／手部裁剪 RGB 时序对照、裁剪与几何消融、服务器上传与预览打包 | [RGB_README.md](rgb_model/RGB_README.md) |
| `landmarks/` | 预训练关节点 + TCN／mean 对照、MediaPipe 消融 | [LANDMARK_README.md](landmarks/LANDMARK_README.md) |
| `pose/` | YOLO-Pose + 二维 TCN、训练场景适配、IPN 关节伪标注扩充、摄像头姿态微调 | [YOLO_POSE_README.md](pose/YOLO_POSE_README.md)、[POSE_DATA_EXPANSION.md](pose/POSE_DATA_EXPANSION.md) |
| `freihand/` | FreiHAND 独立关节监督试验 | [FREIHAND_README.md](freihand/FREIHAND_README.md) |
| `mouse_data/` | 真实鼠标动作数据流程的模型训练、复核与采集包打包 | [MOUSE_DATA_README.md](mouse_data/MOUSE_DATA_README.md) |
| `keypoint_variants/` | 关键点模型宽度变体、高斯热图变体与姿态误差审计 | 无（记录见 `artifacts/ipn/`） |
| `finger_ml/` | MediaPipe 关节点几何特征 + 随机森林的旧版对照预览 | 无（记录见 `models/finger_ml_mediapipe/model_card.json`） |
| `legacy_pipeline/` | 被模型卡校验的共享模块与历史入口（`ipn_data`、`landmark_features`、`rgb_model`、`train_mouse`、`record_mouse`、`demo_yolo_pose` 等） | 无（见下方说明） |

使用约定：

- 每个脚本在文件头用 `sys.path` 声明把仓库根目录和 `experiments/legacy_pipeline/` 加入模块搜索路径，因此共享模块不需要复制。
- 脚本内的 `Path(__file__).resolve().parents[2]` 即仓库根目录，权重、数据与 `runs/` 输出路径相对根目录解析；Slurm 脚本同样改为 `experiments/<主题>/…` 路径，提交目录仍是仓库根目录。
- 本次归档只调整路径，没有重新运行任何实验；`artifacts/` 中的历史快照、提交记录与校验值保持当时的文件名与路径。

溯源与分发相关的文件：

- `experiments/legacy_pipeline/` 中的模块被模型卡或实验记录记录了 SHA-256（如 `extract_code_sha256`、`adapter_code_sha256`、`model_code_sha256`、`crop_code_sha256`），由 `experiments/legacy_pipeline/demo_yolo_pose.py`、`experiments/landmarks/demo_landmarks.py`、`experiments/mouse_data/demo_mouse_model.py`、`experiments/rgb_model/preview_crop_rgb.py` 等入口在运行时校验。这些模块整体移动，内容保持逐字节不变；只有未被任何卡片记录哈希的 `experiments/legacy_pipeline/demo_yolo_pose.py` 因移动后的导入路径改了文件头。
- `experiments/mouse_data/start_mouse_capture.cmd`、`experiments/mouse_data/MOUSE_CAPTURE_QUICKSTART.md`：随 `downloads/gesture_mouse_capture.zip` 扁平分发；采集包由 `python experiments/mouse_data/package_mouse_capture.py` 重新生成。
- `client/package_client.py`、`client/setup_client.py`、`client/run_client.py`、`client/01_setup_windows.cmd`、`client/02_start_camera.cmd`、`client/CLIENT_README.md`：随 `downloads/gesture_mouse_client.zip` 扁平分发；打包脚本按“分发名 → 仓库路径”写入，压缩包内仍是扁平布局，`client/client_paths.py` 让同一份脚本在仓库与解压目录都能定位资源。
