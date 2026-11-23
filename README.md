# 指间控 Gesture Mouse

《深度学习实践》进阶题项目。服务器 GPU 训练 YOLO11n，Windows 使用摄像头或 Android 手机视频流识别手势，实现光标移动、单击和页面滚动。

代码仓库：https://github.com/zxb3/gesture-mouse

直接下载：[Windows 摄像头客户端](downloads/gesture_mouse_client.zip?raw=true) · [项目报告](docs/gesture_mouse_report.pdf)。仓库已包含训练权重 `best.pt`，克隆后无需重新训练即可安装客户端运行。

## 已完成的实验

两组均在 RTX 5090 上完成 45 轮训练。训练/验证/测试为 3000/600/600 张，人物不重叠。先按验证 mAP50-95 选择 416 部署配置，再评估测试集。

| 输入尺寸 | 测试 Precision | 测试 Recall | 测试 mAP50 | 测试 mAP50-95 | Windows CPU 图片 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 416 | 97.94% | 95.76% | 98.59% | 82.91% | 63.06 |
| 320 | 95.30% | 95.84% | 98.17% | 80.62% | 82.19 |

测速硬件为 Ultra 7 265K，使用 CPU、4 个 PyTorch 线程、相同 200 张图片，预热模型及文件缓存。FPS 包含图片解码和模型预测，不含摄像头、显示与鼠标调用。Windows 与服务器的 12 项自动检查均通过，训练后的权重已通过真实模型的视频读取集成检查。

完整数据与原始记录见 `artifacts/experiments.json`，报告见 `docs/gesture_mouse_report.pdf`。本人实机成功率与演示视频仍需补齐。

## 手势与启动

| 手势 / 类别 | 动作 |
| --- | --- |
| 单指 `one` | 连续 3 帧确认后，将手部框中心映射到屏幕并平滑移动 |
| OK `ok` | 先稳定 `one`，再连续 5 帧 OK，执行一次左键单击；保持 OK 不连发 |
| V 字 `peace` | 保持手势并上下移动以滚动页面 |
| 张掌 `palm` | 停止动作并取消待触发点击 |
| 其他姿态 `no_gesture` / 未检测到手 | 停止动作并取消点击预备状态 |

启动时只预览；传入 `--mouse` 后，按空格启用或暂停鼠标控制。Esc/Q 或关闭窗口退出。鼠标移到主屏角落可触发 PyAutoGUI 紧急暂停。

```powershell
Set-Location D:\Code\dl\final_lab\gesture_mouse
python -m pip install -r requirements-windows.txt
python doctor.py
python camera_preview.py --camera 0 --probe
python demo.py --weights best.pt --imgsz 416 --device cpu --camera 0 --mouse --metrics runs/live.json --events runs/live_events.jsonl --record runs/camera_preview.mp4
```

输入尺寸使用 `artifacts/experiments.json` 中 `selection.selected.imgsz` 的值。Android 手机可以通过 Windows 连接摄像头或 DroidCam 等提供虚拟摄像头，也支持手机软件提供的 HTTP MJPEG/RTSP 地址。先用 Windows 相机确认画面，随后关闭相机以释放设备。摄像头 0 不可用时尝试 `--camera 1`、`--camera-backend msmf` 或 `--camera-backend dshow`；使用视频流时换成 `--stream '完整地址'`。画面已经镜像时加 `--no-mirror`。

`--record` 只录制摄像头预览。课程提交视频还应录下桌面操作效果，详见 [演示指南](DEMO_GUIDE.md)。

## 换电脑使用内置摄像头

轻量客户端位于 `output/gesture_mouse_client.zip`，约 4.7 MiB，包含选定权重与运行代码。复制到另一台 Windows 电脑并完整解压，安装 64 位 Python 3.11-3.13，先双击 `01_setup_windows.cmd` 联网安装 CPU 依赖，再双击 `02_start_camera.cmd`。默认摄像头为 0，按空格才启用鼠标。

无需迁移训练环境、数据集或连接 SSH。详细步骤见 [新电脑客户端说明](CLIENT_README.md)。新电脑的摄像头效果与速度需实测；本报告中的 Ultra 7 265K 测速结果仅属于原电脑。使用 `python package_client.py` 可重新生成客户端包。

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
python -m pip install -r requirements-server.txt
mkdir -p logs .ultralytics/Ultralytics
python fetch_hagrid.py --size 30k --revision 40b00da827c57b98efb5bc73f5abf49307c713d4 --prepare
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
train_job=$(sbatch --parsable train.slurm)
sbatch --dependency=afterok:$train_job evaluate.slurm
squeue -u "$USER"
```

Slurm 的分区、account 和 QoS 沿用本账户已有配置，其他集群需要对应修改。每组申请一张 RTX 5090、4 个 CPU、16 GB 内存。设置为 45 epochs 上限、batch=16、seed=42、AdamW、lr0=0.001、余弦调度、weight_decay=0.0005、patience=15、末 10 轮关闭 Mosaic。两组只改变输入尺寸（416 / 320）。

每组先生成验证结果，`select_model.py` 按验证 mAP50-95 固定部署配置，之后评估测试集。已有训练、评估或选型输出会停止执行以避免误用；新实验应使用新名称。中断恢复使用 `train.py train --resume --model .../last.pt --data ... --name 原名称`。

## 同步与本地测速

服务器评估完成后，在 Windows 运行：

```powershell
.\sync_results.ps1
python benchmark.py --weights best_416.pt --images data/gesture_yolo/images/test --imgsz 416 --device cpu --output runs/windows_416.json
python benchmark.py --weights best_320.pt --images data/gesture_yolo/images/test --imgsz 320 --device cpu --output runs/windows_320.json
```

两次使用相同的按文件名排序的 200 张测试图片、4 个 PyTorch 线程、batch=1，并预热 10 张。`prediction_ms` 记录预热后的平均、中位和 P95 耗时；`pipeline_fps` 另含图片解码，不包含摄像头、显示和系统鼠标调用。

也可以使用同一段本地视频测试视频读取路径：

```powershell
python demo.py --weights best_416.pt --video test.mp4 --headless --imgsz 416 --metrics runs/video_416.json
python demo.py --weights best_320.pt --video test.mp4 --headless --imgsz 320 --metrics runs/video_320.json
```

视频测速包含首帧初始化，与预热后的图片测速口径不同。`suggested_actions` 是建议次数，`executed_actions` 是成功向系统发送的次数，均不能自动视为交互成功率。

## 报告与提交

训练目录保存 `args.yaml`、`results.csv`、`environment.json`、曲线、混淆矩阵、权重及验证/测试 `metrics.json`。

```powershell
python qualitative.py --weights best.pt --imgsz 416
python collect_results.py
python -m pip install -r requirements-report.txt
python build_report.py --author '姓名' --student-id '学号' --git-url '仓库链接'
python package_submission.py
```

可视化也使用选中的输入尺寸。PDF 位于 `output/pdf/gesture_mouse_report.pdf`，提交 ZIP 位于 `output/gesture_mouse_submission.zip`。报告脚本使用 Windows SimSun 与 SimHei 字体，其他系统需配置字体路径。交互成功率、误触次数和本人视频按 [演示指南](DEMO_GUIDE.md) 实测，未测记录保持空白。最终文件按课程要求命名为“学号+姓名+选题题目”。

主要入口：数据下载和转换 `fetch_hagrid.py`、`prepare.py`；训练评估 `train.py`；跟踪与控制 `control.py`、`demo.py`；测速和样例 `benchmark.py`、`qualitative.py`；证据汇总、报告和打包 `collect_results.py`、`build_report.py`、`package_submission.py`。上游引用见 [来源说明](THIRD_PARTY_NOTICES.md)。

## 自动检查

不加载真实检测器，不操作系统鼠标或真实摄像头：

```powershell
python -m unittest discover -s tests -v
```

覆盖目录/ZIP 转换一致性、人物隔离、无效标注、点击预备与防连发、跟踪、视频解码、录像与日志、离线校验以及验证集选型。合成检查不能证明真实识别效果；检测效果以固定测试集结果为准，交互效果需另外实测。
