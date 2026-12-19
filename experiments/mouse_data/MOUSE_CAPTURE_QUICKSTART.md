# 前置摄像头采集与辅助标注

这个工具包用于给“食指弯曲＝左键，食指和中指一起弯曲＝右键”采集训练视频。不会操作系统鼠标。需要 Windows、Python 3.10–3.13 和普通前置摄像头。首次安装依赖需要联网。

完整项目：https://github.com/zxb3/gesture-mouse 。压缩包只包含采集、标注和复核工具；模型训练入口位于完整仓库。

## 开始录制

解压到普通目录，双击 `start_mouse_capture.cmd`。第一次会创建独立环境并安装依赖。出现预览后按空格开始，默认录制两分钟；Q/Esc 提前结束。镜像仅用于预览，保存的是无骨架、无文字覆盖的原始视频。

录制中可以按 1/2/3/4 切换提示：移动／单指左键／双指右键／其他动作。这些按键只记录采集提示，不是训练真值。食指和中指伸直作为中立姿态，无名指、小指自然放松；先从较慢的完整弯伸开始。

第一批建议采集三个不同条件的训练录像，每个两分钟；再单独录制一个验证录像。每段包含：

- 20 秒：食指、中指伸直，移动手掌，改变手的位置。
- 20 秒：食指弯下再伸直，中指保持伸直，动作之间短暂停顿。
- 20 秒：食指、中指一起弯下再伸直，动作之间短暂停顿。
- 20 秒：其他动作，例如自然调整手势、仅弯中指、遮挡、手离开画面；这些不能触发点击。
- 40 秒：混合执行，并改变速度、位置、距离，包含连续两次点击。

每段都覆盖四类动作。三个训练录像可分别用正常光照／较暗环境／不同距离或背景；左右手分别采集。第一轮的两分钟建议只是起点，不代表达到准确率要求所需的充分数据量。

在 PowerShell 中运行可明确设置录像批次（在解压目录打开终端）：

```powershell
.\start_mouse_capture.cmd --session train_01 --split train
.\start_mouse_capture.cmd --session train_02 --split train
.\start_mouse_capture.cmd --session train_03 --split train
.\start_mouse_capture.cmd --session val_01 --split val
```

每条命令完成后再执行下一条。更换参与者时增加 `--person p02`；名字使用匿名英文或数字。同一个参与者可重复使用同一 person ID，session ID 必须不同。

个人适配评估允许同一人使用独立训练／验证录像；准备数据时要显式使用 `--split-unit session`。如果要证明跨人效果，应将不同人分到训练／验证，使用默认 person 划分。不要复制同一视频到不同集合。

## 辅助标注与人工复核

每段录像保存在 `data/mouse_sessions/me/批次名/`，包含 `video.avi`、`timestamps.jsonl`、`session.json`。实际帧时间存于 sidecar；不能随意剪辑视频或改时间文件。

先以一个训练录像为例：

```powershell
.\.capture-venv\Scripts\python.exe annotate_mouse.py annotate --session data/mouse_sessions/me/train_01
.\.capture-venv\Scripts\python.exe review_mouse.py --session data/mouse_sessions/me/train_01 --reviewer me
```

复核窗口循环播放每段候选动作：A 接受建议标签，R 拒绝，N 暂时跳过，Q 退出并保存已做决定。按 1/2/3/4 可以纠正为中立／左键／右键／其他。`unlabeled` 不能直接按 A 接受，必须纠正或拒绝。其他三段也分别标注和复核。

自动规则只生成候选；没有人工接受的片段不会进入训练。先检查按个人习惯弯指时能否生成正确候选，再批量采集。默认弯曲／伸直门限为 110°／150°，可在首次标注时使用 `--bend` 和 `--release` 调整；已经完成的标注不覆盖。

你可以先把整个 `data/mouse_sessions/` 文件夹带回项目电脑，集中完成标注和训练。原视频和标注默认不进 Git。

当前尚无新采集数据的准确率结果；已有 IPN 的 70.62% macro-F1 是另一套 14 类任务的验证指标，不能当作这四类实际鼠标操作的准确率。
