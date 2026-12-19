"""Build a Chinese PDF report directly from validated experimental evidence."""
import argparse
from datetime import date
import json
from pathlib import Path
from xml.sax.saxutils import escape


def make_figures(evidence, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#245a81", "#c66a31")
    fig, ax = plt.subplots(figsize=(10, 2.3))
    ax.set(xlim=(-.15, 10.15), ylim=(0, 2.3))
    ax.axis("off")
    labels = ["Camera\nRGB frames", "YOLO11n\nHand selection", "MediaPipe\n21 landmarks",
              "Timed control\nPalm / finger joints", "Desktop\nLeft / right / drag"]
    for i, label in enumerate(labels):
        x = i * 2.02
        ax.add_patch(FancyBboxPatch((x, .55), 1.75, 1.05, boxstyle="round,pad=0.07",
                                   facecolor="#eff4f7", edgecolor="#7792a3"))
        ax.text(x + .875, 1.075, label, ha="center", va="center", fontsize=9)
        if i < 4:
            ax.annotate("", xy=(x + 1.94, 1.075), xytext=(x + 1.82, 1.075),
                        arrowprops={"arrowstyle": "->", "color": "#526775"})
    fig.savefig(destination / "system.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.axis("off")
    ax.set(xlim=(0, 10), ylim=(0, 4))
    nodes = [(.2, 2.9, "RGB input\n416 or 320"), (2.45, 2.9, "Backbone\nConv + C3k2"),
             (4.7, 2.9, "SPPF + C2PSA\nContext features"), (4.7, 1.15, "Neck\nUpsample / Concat / C3k2"),
             (7.15, 1.15, "Detect P3 / P4 / P5\nStride 8 / 16 / 32")]
    for x, y, label in nodes:
        ax.add_patch(FancyBboxPatch((x, y), 2.05, .75, boxstyle="round,pad=0.05",
                                   facecolor="#eff4f7", edgecolor="#7792a3"))
        ax.text(x + 1.025, y + .375, label, ha="center", va="center", fontsize=9)
    for a, b in [((2.3, 3.275), (2.4, 3.275)), ((4.55, 3.275), (4.65, 3.275)),
                 ((5.725, 2.85), (5.725, 1.95)), ((6.8, 1.525), (7.1, 1.525))]:
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#526775"})
    ax.annotate("", xy=(4.65, 1.525), xytext=(3.475, 2.85),
                arrowprops={"arrowstyle": "->", "color": "#526775", "connectionstyle": "angle,angleA=-90,angleB=180"})
    ax.text(2.7, .55, "Multi-scale backbone features", color="#526775", fontsize=9)
    ax.text(8.175, .6, "Boxes + class scores\n5 classes", ha="center", fontsize=9)
    fig.savefig(destination / "architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.25))
    for run, color in zip(evidence["runs"], colors):
        rows = run["history"]
        epochs = [row["epoch"] for row in rows]
        axes[0].plot(epochs, [row["metrics/mAP50(B)"] for row in rows], label=str(run["imgsz"]), color=color)
        axes[1].plot(epochs, [row["metrics/mAP50-95(B)"] for row in rows], label=str(run["imgsz"]), color=color)
    for ax, label in zip(axes, ("Validation mAP50", "Validation mAP50-95")):
        ax.set(xlabel="Epoch", ylabel=label, ylim=(0, 1))
        ax.grid(alpha=.18)
        ax.legend(title="Input")
    fig.tight_layout()
    fig.savefig(destination / "learning.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.1))
    names = ["one", "ok", "peace", "palm", "no_gesture"]
    for offset, run, color in zip((-.18, .18), evidence["runs"], colors):
        ax.bar([i + offset for i in range(5)], [run["test"]["per_class"][name]["map50_95"] for name in names],
               width=.34, label=str(run["imgsz"]), color=color)
    ax.set(xticks=range(5), xticklabels=names, ylabel="Test AP50-95", ylim=(0, 1))
    ax.legend(title="Input", ncols=2)
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    fig.savefig(destination / "classes.png", dpi=200)
    plt.close(fig)


def build(evidence, root, output, author="", student_id="", git_url=""):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                   Image, PageBreak, KeepTogether)

    fonts = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("Song", str(fonts / "simsun.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Hei", str(fonts / "simhei.ttf")))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CN", fontName="Song", fontSize=10.2, leading=17,
                              spaceAfter=8, wordWrap="CJK"))
    styles.add(ParagraphStyle(name="HeadingCN", fontName="Hei", fontSize=14, leading=21,
                              spaceAfter=12, spaceBefore=5, textColor=colors.black))
    styles.add(ParagraphStyle(name="TitleCN", fontName="Hei", fontSize=20, leading=29,
                              spaceAfter=18, textColor=colors.black))
    styles.add(ParagraphStyle(name="CaptionCN", fontName="Song", fontSize=9, leading=13,
                              alignment=TA_CENTER, spaceAfter=10, textColor=colors.HexColor("#555555")))
    styles.add(ParagraphStyle(name="CellCN", fontName="Song", fontSize=9.2, leading=14, wordWrap="CJK"))
    story = []
    figures = root / "artifacts/figures"
    make_figures(evidence, figures)
    page_w = A4[0] - 96
    def p(text, style="CN"):
        story.append(Paragraph(text, styles[style]))
    def heading(text):
        p(text, "HeadingCN")
    def table(rows, widths=None):
        cells = [[Paragraph(escape(str(cell)), styles["CellCN"]) for cell in row] for row in rows]
        item = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7edf2")),
            ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#d9d9d9")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([item, Spacer(1, 12)])
    def picture(path, caption, width=page_w, max_height=330):
        item = Image(str(path))
        factor = min(width / item.imageWidth, max_height / item.imageHeight)
        item.drawWidth, item.drawHeight = item.imageWidth * factor, item.imageHeight * factor
        story.append(KeepTogether([item, Spacer(1, 5), Paragraph(caption, styles["CaptionCN"])]))
    def page():
        story.append(PageBreak())
    pct = lambda value: f"{value * 100:.2f}%"
    selected = evidence["selection"]["selected"]
    winner = next(r for r in evidence["runs"] if r["imgsz"] == selected["imgsz"])
    test = winner["test"]
    dataset = evidence["dataset"]
    source = evidence["source"]

    p("基于目标检测的手势鼠标操控", "TitleCN")
    p("深度学习实践课程项目报告", "HeadingCN")
    if author or student_id:
        p(f"姓名：{escape(author)}　学号：{escape(student_id)}")
    p(f"实验日期：{date.today().isoformat()}　模型：Ultralytics YOLO11n")
    p("本项目使用自行训练的 YOLO11n 检测并选择手部，结合上游预训练的 MediaPipe 21 点模型，按掌部位置与食指、中指关节变化控制移动、左右键、拖拽和滚动。新版采用按时间确认、按键边沿与丢手释放机制；旧静态手势控制保留为可复现基线。")
    p(f"在固定的人物隔离划分上，分别训练 416 与 320 两种输入尺寸。依据验证集 mAP50-95 选择 {selected['imgsz']} 作为部署配置，其测试集 mAP50 为 {pct(test['map50'])}，mAP50-95 为 {pct(test['map50_95'])}。测试集含 600 张未见人物图像。")
    table([["交付部分", "内容与验证状态"],
           ["数据与训练", "4200 张图像；两组独立训练；人物隔离检查通过"],
           ["检测评估", "验证集选型；固定测试集指标、分类别结果和可视化"],
           ["桌面程序", "支持摄像头/手机视频流、鼠标控制、录像和事件日志"],
           ["实机验收", "待本人接入摄像头，记录交互成功率并录制操作演示"]], [100, page_w - 100])
    picture(figures / "system.png", "图 1　系统处理流程", max_height=135)
    p("检测分数衡量图像上的框与类别预测能力；图片推理吞吐率衡量程序速度。两者均不能替代真实的点击、移动、滚动成功率。当前报告未填入未经测量的交互结果。")

    page()
    heading("一 数据来源与预处理")
    p("数据来自 HaGRID 的 30k 384p 缩小版，发布者为 cj-mills，许可为 CC-BY-SA-4.0。该版本提供图像及原始 JSON 标注，其中 user_id 标识人物，bboxes 使用归一化的左上角坐标与宽高。[1][2]")
    p(f"本次固定的数据版本为 {source['revision']}。下载记录保存来源、版本号及压缩包校验值；划分清单保存每张图片的文件名、人物和所属集合。")
    p("训练保留 one、ok、peace、palm 四种原基线手势，其他所有有框手势统一映射为 no_gesture。该类别是其他姿势的集合，不代表无人背景；多手图像保留全部框，因此图片数均衡不等于框数均衡。新版不按这五个类别触发鼠标键，而以检测框关联关键点；本次未新增弯指标签或重训模型。")
    p("对 seed 与 user_id 计算 SHA-256，将人物映射到 80%/10%/10% 的训练、验证和测试桶，再在每个集合中按主要手势抽样。每类上限分别为 600、120、120 张；本次均达到上限，未复制图片补足数量。三组人物集合的交集为 0。")
    rows = [["集合", "图像数", "标注框数", "人物数"]]
    for split, label in (("train", "训练"), ("val", "验证"), ("test", "测试")):
        stats = dataset["splits"][split]
        rows.append([label, sum(stats["images"].values()), sum(stats["boxes"].values()), stats["subjects"]])
    table(rows, [95, 110, 125, page_w - 330])
    rows = [["类别", "训练框数", "验证框数", "测试框数"]]
    for name in ("one", "ok", "peace", "palm", "no_gesture"):
        rows.append([name] + [dataset["splits"][s]["boxes"].get(name, 0) for s in ("train", "val", "test")])
    table(rows, [125, 125, 125, page_w - 375])
    p("将原始 (x, y, w, h) 转换为 YOLO 的 (x+w/2, y+h/2, w, h)，并将超出图像的边界裁剪到 [0,1]。拒绝非有限数、无效框、缺失人物 ID 和框数与标签数不一致的记录；以暂存目录完成转换后再发布数据，避免留下半成品。")

    page()
    heading("二 模型结构与训练目标")
    p("采用 YOLO11n 的目标检测模型，并从 COCO 预训练权重迁移初始化。修改检测头输出为 5 类，其他层尽可能复用预训练参数。n 规模通过较小的深度与通道数降低部署成本；所用网络包含 C3k2、SPPF 和 C2PSA 模块。[3]")
    picture(figures / "architecture.png", "图 2　依据所用模型配置绘制的 YOLO11n 结构示意", max_height=235)
    p("骨干网络逐级提取图像特征，SPPF 聚合上下文，C2PSA 加强特征表达。颈部通过上采样、拼接和 C3k2 融合多尺度特征，在 P3、P4、P5 三个尺度输出检测结果，步长分别为 8、16、32。输出包含边界框和各手势的类别置信度。")
    p("训练目标包含边界框回归、分类和分布焦点损失，默认增益分别为 7.5、0.5、1.5。模型通过定位监督学习手部位置，通过类别监督学习可执行指令与其他手势的区别。损失和训练实现来自 Ultralytics；本项目独立实现数据转换、人物划分、控制状态机、实验流程和部署程序。")
    p(f"训练日志中的未融合模型参数量为 2,590,815；最终评估加载模型的参数量为 {test['hardware']['parameters']:,}，两者可能因推理融合而不同。推理先按置信度筛选并执行非极大值抑制，再由跟踪器选定一只手交给控制模块。")

    page()
    heading("三 实验设置与优化过程")
    env = winner["environment"]
    p(f"训练硬件为 NVIDIA GeForce RTX 5090，单作业使用一张 GPU、4 个 CPU 线程和 16 GB 内存，使用 Slurm 调度。Python {env['python'].split()[0]}，PyTorch {env['packages']['torch']}，Ultralytics {env['packages']['ultralytics']}。两种输入尺寸各运行一组训练，未做多随机种子重复。")
    args = winner["args"]
    table([["参数", "配置"], ["输入尺寸对比", "416×416 与 320×320"],
           ["训练上限 / 早停耐心", f"{args['epochs']} epochs / {args['patience']} epochs"],
           ["优化器 / batch", f"{args['optimizer']} / {args['batch']}"],
           ["初始学习率 / 末端比例", f"{args['lr0']} / {args['lrf']}"],
           ["权重衰减 / 随机种子", f"{args['weight_decay']} / {args['seed']}"],
           ["调度 / 混合精度", f"余弦学习率 / AMP={args['amp']}"],
           ["增强", "HSV、随机平移缩放、水平翻转、Mosaic；末 10 轮关闭 Mosaic"]], [145, page_w - 145])
    p("优化重点是输入分辨率对检测质量与部署速度的影响。两组实验共享数据与预训练权重，保持 seed、优化器、学习率、batch、增强与训练上限一致，只改变输入尺寸。根据验证集 mAP50-95 选择部署方案，随后固定该选择，再分别报告测试结果。")
    picture(figures / "learning.png", "图 3　逐轮验证集指标，来自原始 results.csv", max_height=205)
    p("best.pt 由训练过程中的验证指标保存；last.pt 用于中断恢复。没有将测试集用于阈值搜索或重新选择部署模型。当前对比只支持对这两个已测配置作判断，不能证明其他模型或超参数的优劣。")

    page()
    heading("四 测试结果与对比分析")
    rows = [["输入", "Precision", "Recall", "mAP50", "mAP50-95"]]
    for run in evidence["runs"]:
        rows.append([str(run["imgsz"])] + [pct(run["test"][key]) for key in ("precision", "recall", "map50", "map50_95")])
    table(rows, [55, 110, 110, 110, page_w - 385])
    p("Precision 与 Recall 反映检测查准率与查全率；mAP50 使用 IoU=0.50，mAP50-95 对 IoU=0.50 至 0.95 的多个阈值求平均。采用 Ultralytics 标准检测评估，P/R 来自其置信度曲线选取的工作点，不直接等于部署时 conf=0.60 的 P/R。")
    picture(figures / "classes.png", "图 4　各类别测试 AP50-95", max_height=190)
    rows = [["部署模型类别", "Precision", "Recall", "AP50", "AP50-95"]]
    for name, values in test["per_class"].items():
        rows.append([name] + [pct(values[k]) for k in ("precision", "recall", "map50", "map50_95")])
    table(rows, [100, 100, 100, 100, page_w - 400])
    a, b = evidence["runs"]
    delta = (a["test"]["map50_95"] - b["test"]["map50_95"]) * 100
    p(f"416 相对 320 的测试 mAP50-95 差值为 {delta:+.2f} 个百分点。部署选择依据验证集完成，选择为 {selected['imgsz']}；测试结果用于报告泛化表现。该实验仅采用一个人物划分与一个随机种子，未估计置信区间，不能将较小差异解释为稳定的统计优势。")

    page()
    heading("五 本地推理速度与可视化")
    benchmarks = [run["windows_benchmark"] for run in evidence["runs"]]
    if all(benchmarks):
        config = benchmarks[0]
        p(f"在同一 Windows 主机上，处理器为 {escape(config['processor'])}。使用 {config['device']}、{config['threads']} 个 PyTorch 线程，按相同文件顺序处理 {config['measured_frames']} 张测试图像，batch=1。每组先读入所有待测文件以统一文件缓存，再预热 {config['warmup_frames']} 张；这两步不计入统计。预测耗时包含预处理、推理与后处理，吞吐率还包含图片解码。")
        rows = [["输入", "平均预测 ms", "中位 ms", "P95 ms", "图片流水线 FPS"]]
        for run in evidence["runs"]:
            result = run["windows_benchmark"]
            rows.append([run["imgsz"], f"{result['prediction_ms']['mean']:.2f}",
                         f"{result['prediction_ms']['median']:.2f}", f"{result['prediction_ms']['p95']:.2f}",
                         f"{result['pipeline_fps']:.2f}"])
        table(rows, [50, 110, 100, 100, page_w - 360])
        p("上述 FPS 来自离线图片处理，不包含摄像头采集、窗口显示或操作系统鼠标调用，因此不作为实机端到端帧率。逐图文件清单、软件版本和原始耗时摘要保存在 runs/windows_416.json 与 runs/windows_320.json。")
    else:
        p("本地图片推理速度尚未测量，不能根据 GPU 评估耗时推断 Windows 实时帧率。")
    qualitative = root / "artifacts/qualitative.jpg"
    if qualitative.exists():
        picture(qualitative, "图 5　每类按文件名取首张测试图，另加第二张其他姿态图。绿框为标注，橙框为 conf≥0.60 的预测", max_height=385)
    p("固定选样规则保存在 qualitative.json，未依据预测质量筛选图片。手部尺寸、遮挡、光照与相似姿态可能造成漏检或混淆；具体错误分布应结合混淆矩阵及本人实机记录检查。")

    page()
    heading("六 手势控制策略与部署")
    table([["姿态", "动作", "触发条件"],
           ["两指伸直、拇指展开", "掌部移动", "中立确认 200 ms；手腕与四个掌指关节均值定位"],
           ["食指弯下／伸直", "左键按下／释放", "另一指伸直；按下确认 70 ms，释放确认 50 ms"],
           ["中指弯下／伸直", "右键按下／释放", "另一指伸直；保持弯曲不重复按下"],
           ["食指弯曲并移动", "左键拖拽", "保持左键按下；伸直食指后释放"],
           ["两指伸直时收拢拇指", "滚动模式", "模式确认 180 ms；拇指展开后返回移动"],
           ["丢手或两指同时弯曲", "释放并停止", "恢复前重新确认中立姿态；空格可暂停"]], [105, 100, page_w - 205])
    p("YOLO 阈值为 0.60，跟踪半径为 0.24，连续丢失 4 帧后重新获取。关键点须匹配选定手框；主关节弯曲阈值为 110°，伸直为 145°。拇指展开比例为拇指尖到食指根部距离除以掌宽，≤0.45 为收拢、≥0.75 为展开。阈值需个人摄像头校准。[5]")
    p("移动采用中心 68% 区域的位移增益，指数滤波时间常数 75 ms；点击起始短暂吸收抖动，随后允许拖拽。退出滚动或重新入镜会重新建立掌部起点并保留光标位置。滚动每累计 0.055 屏幕归一化位移产生一步，每次至多 3 步并保留余量。")
    p("程序启动时只预览，按空格启用。丢手、暂停、退出或角落紧急停止均释放已持有按键。日志记录关节数值、模式和带左右键信息的动作列表；发送成功不等于任务成功。旧基线用 --control gestures 复现。以上图片 FPS 不包含新增关键点识别，新版端到端速度须另测。")
    heading("七 局限与下一步验证")
    p("本地摄像头尚未接入，移动、点击、滚动的真实任务成功率以及静止误触次数尚未测量。交付代码包含逐次交互记录表和演示操作步骤；最终课程视频应由本人实际操作录制，并同时展示桌面效果与摄像头预览，时长控制在 10 秒到 2 分钟。")
    p("公共图像与个人摄像头之间存在视角、距离和背景差异，弯指姿态也可能漏检；关键点深度估计和遮挡会影响关节角度。新版时序测试与真实模型离线联调不能代替本人操作。原检测 mAP 仅衡量 HaGRID 类别与框，不能作为左右键或拖拽准确率。")

    page()
    heading("八 复现与提交说明")
    p("项目目录包含数据下载与转换、训练评估、Slurm 提交、Windows 推理、测速、固定测试样例可视化及本报告生成脚本。数据划分清单、来源信息、实验参数、逐轮曲线、环境和模型选择均已保存，可核验结果来源。")
    table([["步骤", "入口"], ["下载和人物划分", "experiments/server/fetch_hagrid.py；experiments/server/prepare.py"],
           ["两组训练", "scripts/train.slurm；experiments/server/train.py"], ["验证集选型和测试", "experiments/server/select_model.py；scripts/evaluate.slurm"],
           ["本地推理和录像", "client/demo.py；client/finger_control.py；client/hand_landmarks.py"], ["Windows 速度对比", "experiments/server/benchmark.py"],
           ["证据汇总和报告", "experiments/server/collect_results.py；build_report.py"],
           ["本人实机试验", "docs/DEMO_GUIDE.md；client/interaction_trials.csv"]], [160, page_w - 160])
    if git_url:
        p(f"代码 Git 仓库：{escape(git_url)}")
    else:
        p("代码已作为本地项目整理；提交课程前需补充远程 Git 仓库链接。")
    p("代码引用说明：Ultralytics 提供 YOLO11 网络、预训练权重、训练与检测评估；MediaPipe 提供预训练手部关键点模型（float16/1，SDK 0.10.35），本项目未微调该模型。OpenCV 处理视频，PyAutoGUI 调用桌面输入。自行实现数据划分、关节控制状态机、跟踪映射、实验自动化、录像日志与报告；未将上游网络声明为自创。")
    heading("参考资料")
    p('[1] Kapitanov 等. HaGRID 数据集官方仓库. https://github.com/hukenovs/hagrid')
    p('[2] cj-mills. HaGRID Sample 30k 384p. https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p')
    p('[3] Ultralytics. YOLO11 模型文档. https://docs.ultralytics.com/models/yolo11/')
    p('[4] Ultralytics. 源代码与软件许可. https://github.com/ultralytics/ultralytics')
    p('[5] Google. MediaPipe Hand Landmarker. https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker')
    p(f"数据版本：{source['revision']}")
    if source.get("sha256"):
        p(f"压缩包 SHA-256：{source['sha256']}")

    output.parent.mkdir(parents=True, exist_ok=True)
    def footer(canvas, doc):
        canvas.setFont("Song", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawCentredString(A4[0] / 2, 25, f"手势鼠标操控  |  {doc.page}")
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=48, leftMargin=48,
                            topMargin=42, bottomMargin=44, title="基于目标检测的手势鼠标操控",
                            author=author or "Gesture Mouse Project")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("artifacts/experiments.json"))
    parser.add_argument("--output", type=Path, default=Path("output/pdf/gesture_mouse_report.pdf"))
    parser.add_argument("--author", default="")
    parser.add_argument("--student-id", default="")
    parser.add_argument("--git-url", default="")
    args = parser.parse_args()
    build(json.loads(args.evidence.read_text(encoding="utf-8")), Path(__file__).resolve().parent,
          args.output, args.author, args.student_id, args.git_url)
    print(args.output.resolve())
