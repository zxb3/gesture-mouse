"""Quality-screen expanded teacher predictions and export a browsable pose dataset."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import quote

import cv2
import numpy as np

from audit_landmarks import EDGES
from expand_ipn_pose import frame_path, rank, read_jsonl, write_json
from ipn_data import LABELS, MEANINGS, sha256


def hand_annotation(points, mask, width, height):
    if not mask:return None, "not_observed"
    points = np.asarray(points)
    if not np.isfinite(points).all():return None, "nonfinite"
    metric = points * [width, height, width]
    palm = max(np.linalg.norm(metric[9] - metric[0]), np.linalg.norm(metric[17] - metric[5]))
    if palm < 8:return None, "palm_under_8px"
    xy = points[:, :2]
    inside = ((xy >= 0) & (xy <= 1)).all(1)
    if inside.sum() < 17:return None, "fewer_than_17_in_bounds"
    low, high = xy[inside].min(0), xy[inside].max(0)
    span = high - low
    low, high = np.maximum(0, low - .05 * span), np.minimum(1, high + .05 * span)
    if min(high - low) < .02:return None, "tiny_box"
    bbox = [*((low + high) / 2), *(high - low)]
    values = [0., *bbox]
    for point, valid in zip(xy, inside):values.extend([*np.clip(point, 0, 1), 2. if valid else 0.])
    annotation = {"line": " ".join(f"{float(value):.8g}" for value in values),
                  "xy": np.round(np.clip(xy, 0, 1), 5).tolist(), "visibility": np.where(inside, 2, 0).tolist(),
                  "bbox": np.round(bbox, 5).tolist(), "palm_pixels": round(float(palm), 2)}
    return annotation, None


def render(image, annotations, title):
    image = image.copy();h, w = image.shape[:2]
    for annotation in annotations:
        xy = [(round(x * w), round(y * h)) for x, y in annotation["xy"]]
        visible = annotation["visibility"]
        cx, cy, bw, bh = annotation["bbox"]
        cv2.rectangle(image, (round((cx - bw / 2) * w), round((cy - bh / 2) * h)),
                      (round((cx + bw / 2) * w), round((cy + bh / 2) * h)), (255, 170, 30), 1)
        for a, b in EDGES:
            if visible[a] and visible[b]:cv2.line(image, xy[a], xy[b], (40, 230, 40), 1, cv2.LINE_AA)
        for i, point in enumerate(xy):
            if visible[i]:cv2.circle(image, point, 2, (20, 30, 255), -1)
    image = cv2.resize(image, (320, 240))
    cv2.rectangle(image, (0, 0), (320, 25), (20, 20, 20), -1)
    cv2.putText(image, title[:47], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1)
    return image


def gallery(folder, samples):
    # Embedded data avoids file:// fetch/CORS restrictions; only the current page loads images.
    payload = []
    for row in samples:
        payload.append({"id": row["sample_id"], "split": row["pose_split"], "label": row["action_label"],
                        "meaning": row["action_meaning"], "group": row["group"], "frame": row["frame"],
                        "origin": row["prediction_origin"], "flags": row["review_flags"],
                        "image": "../" + quote(row["image"], safe="/"), "label_file": "../" + quote(row["label_file"], safe="/"),
                        "hands": [{key: hand[key] for key in ("xy", "visibility", "bbox")} for hand in row["hands"]]})
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>IPN 扩充伪标注抽查</title>
<style>body{font:15px system-ui;margin:24px;background:#f4f6f8;color:#172331}h1{font-size:24px}p{max-width:1100px;line-height:1.7}.tools{position:sticky;top:0;background:#f4f6f8;padding:12px 0;z-index:1;display:flex;gap:12px;flex-wrap:wrap}select,button{font:inherit;padding:7px}#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:15px}.card{background:white;padding:12px;border-radius:10px;box-shadow:0 1px 4px #0001}canvas{width:100%;height:auto;background:#e5e8ea}.meta{font-size:13px;line-height:1.7;overflow-wrap:anywhere}.warn{color:#914300}a{color:#145fa0}</style>
<h1>IPN 训练人物 · 扩充关节伪标注</h1>
<p>绿色为骨架、红色为关节点、蓝色为框。点来自 MediaPipe 自动预测，尚未人工逐点校正。图片上的 G01/G02 等是原视频片段的动作类别；同一点击片段中可以出现伸展、弯曲与过渡帧，不能把它当作该帧的鼠标按下标签。</p>
<p>这里的 train/val 是原训练人物内部固定的 24/6 组姿态划分。原动作验证人物与测试人物均未进入此数据集。可先看 <a href="overview.jpg">各类概览</a>、<a href="click_sequences.jpg">点击动作序列</a>和<a href="needs_review.jpg">待关注样例</a>。</p>
<div class="tools"><select id="part"><option value="">全部姿态子集</option><option>train</option><option>val</option></select><select id="action"><option value="">全部原动作类别</option></select><select id="origin"><option value="">新增＋复用预测</option><option value="new">仅新增预测</option><option value="reused">仅复用预测</option></select><select id="quality"><option value="">全部质量提示</option><option value="flagged">有复核提示</option><option value="clean">无几何提示</option></select><button id="previous">上一页</button><button id="next">下一页</button><span id="count"></span></div><div id="grid"></div>
<script>const data=DATA_JSON,edges=EDGES_JSON;let page=0,filtered=[];const $=id=>document.getElementById(id);for(const label of [...new Set(data.map(x=>x.label))].sort()){let o=document.createElement('option');o.value=label;o.textContent=label+' '+data.find(x=>x.label===label).meaning;$('action').append(o)}
function show(reset=false){if(reset)page=0;filtered=data.filter(x=>(!$('part').value||x.split===$('part').value)&&(!$('action').value||x.label===$('action').value)&&(!$('origin').value||x.origin===$('origin').value)&&(!$('quality').value||($('quality').value==='flagged'?x.flags.length:!x.flags.length)));page=Math.max(0,Math.min(page,Math.ceil(filtered.length/24)-1));$('grid').replaceChildren();$('count').textContent=filtered.length+' 张 · 第 '+(page+1)+' / '+Math.max(1,Math.ceil(filtered.length/24))+' 页';for(const x of filtered.slice(page*24,page*24+24)){let card=document.createElement('div');card.className='card';let canvas=document.createElement('canvas');canvas.width=320;canvas.height=240;card.append(canvas);let m=document.createElement('div');m.className='meta';m.textContent=x.label+' '+x.meaning+' | '+x.split+' | '+x.origin+String.fromCharCode(10)+x.id;m.style.whiteSpace='pre-line';card.append(m);let links=document.createElement('div');for(const [name,url] of [['原图',x.image],['YOLO标签',x.label_file]]){let a=document.createElement('a');a.textContent=name+' ';a.href=url;a.target='_blank';links.append(a)}card.append(links);if(x.flags.length){let f=document.createElement('div');f.className='warn';f.textContent=x.flags.join(', ');card.append(f)}$('grid').append(card);let image=new Image();image.onload=()=>{let c=canvas.getContext('2d');c.drawImage(image,0,0,320,240);for(const h of x.hands){let [cx,cy,w,bh]=h.bbox;c.strokeStyle='#43a8ff';c.lineWidth=1;c.strokeRect((cx-w/2)*320,(cy-bh/2)*240,w*320,bh*240);c.strokeStyle='#32ef55';for(const [a,b] of edges){if(!h.visibility[a]||!h.visibility[b])continue;c.beginPath();c.moveTo(h.xy[a][0]*320,h.xy[a][1]*240);c.lineTo(h.xy[b][0]*320,h.xy[b][1]*240);c.stroke()}c.fillStyle='#ff3030';h.xy.forEach(([a,b],i)=>{if(h.visibility[i]){c.beginPath();c.arc(a*320,b*240,2,0,7);c.fill()}})}};image.src=x.image}}for(const id of ['part','action','origin','quality'])$(id).onchange=()=>show(true);$('previous').onclick=()=>{page--;show()};$('next').onclick=()=>{page++;show()};show();</script></html>'''
    text = template.replace("DATA_JSON", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c"))
    (folder / "index.html").write_text(text.replace("EDGES_JSON", json.dumps(EDGES)), encoding="utf-8")


def export(args):
    root = args.dataset
    if (root / "dataset_audit.json").exists():raise FileExistsError("Completed dataset is immutable")
    plan = json.loads((root / "plan.json").read_text())
    metadata = json.loads((root / "teacher_cache/metadata.json").read_text())
    if sha256(root / "teacher_cache/landmarks.npz") != metadata["data_sha256"]:
        raise ValueError("Teacher cache checksum mismatch")
    if sha256(root / "requested_frames.jsonl") != plan["requested_frames_sha256"]:
        raise ValueError("Requested frame manifest checksum mismatch")
    with np.load(root / "teacher_cache/landmarks.npz", allow_pickle=False) as data:
        points, features, sizes = data["points"], data["features"], data["sizes"]
        keys = list(zip(data["videos"].tolist(), data["frames"].tolist()))
    rows = read_jsonl(root / "requested_frames.jsonl")
    if keys != [(r["video"], r["frame"]) for r in rows]:raise ValueError("Cache key ordering mismatch")
    baseline = json.loads(args.baseline_audit.read_text())
    mandatory = {(r["video"], r["frame"]) for split in ("train", "val") for r in baseline["selected_frames"][split]}
    pool = defaultdict(list);quality_rows = [];per_reason = Counter();annotations = []
    for position, row in enumerate(rows):
        hands, dropped = [], []
        for p, mask in zip(points[position], features[position, :, -1]):
            annotation, reason = hand_annotation(p, mask, *sizes[position])
            if annotation:hands.append(annotation)
            elif mask:dropped.append(reason)
        flags = []
        if len(hands) == 2:flags.append("two_hands")
        if any(0 in hand["visibility"] for hand in hands):flags.append("some_joints_out_of_frame")
        if any(hand["palm_pixels"] < 12 for hand in hands):flags.append("small_palm")
        if dropped:flags.append("some_hands_excluded")
        status = "eligible" if hands else "no_valid_pose_not_assumed_negative"
        per_reason[status] += 1
        quality_rows.append(dict(row, status=status, review_flags=flags, hands=len(hands), dropped_reasons=dropped))
        annotations.append(hands)
        if hands:pool[row["pose_split"], row["action_label"]].append(position)
    (root / "frame_quality.jsonl").write_text("".join(json.dumps(row) + "\n" for row in quality_rows))
    samples, seen, duplicates = [], {}, Counter()
    # Validation owns exact-image duplicates; training is never allowed to reuse those pixels.
    for split in ("val", "train"):
        for label in LABELS:
            cap = (512 if label in {"G01", "G02", "G08", "G09"} else 256) if split == "val" else (2048 if label in {"G01", "G02", "G08", "G09"} else 1024)
            candidates = sorted(pool[split, label], key=lambda i: (keys[i] not in mandatory, rank(f"{rows[i]['video']}:{rows[i]['frame']}")))
            accepted = 0
            for i in candidates:
                if accepted >= cap:break
                row = rows[i];source = frame_path(args, row);digest = sha256(source)
                if digest in seen:
                    duplicates["cross_split" if seen[digest] != split else "within_split"] += 1;continue
                seen[digest] = split
                name = f"{row['video']}_{row['frame']:06d}"
                image_path, label_path = root / "images" / split / (name + ".jpg"), root / "labels" / split / (name + ".txt")
                image_path.parent.mkdir(parents=True, exist_ok=True);label_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, image_path)
                label_path.write_text("\n".join(hand["line"] for hand in annotations[i]) + "\n")
                samples.append(dict(row, sample_id=name, image=str(image_path.relative_to(root)).replace("\\", "/"),
                                    label_file=str(label_path.relative_to(root)).replace("\\", "/"), image_sha256=digest,
                                    label_sha256=sha256(label_path), review_flags=quality_rows[i]["review_flags"],
                                    hands=annotations[i], baseline_sample=keys[i] in mandatory))
                accepted += 1
    samples.sort(key=lambda row: (row["pose_split"], row["action_label"], row["sample_id"]))
    (root / "sample_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
    config = (f"path: {json.dumps(str(root.resolve()))}\ntrain: images/train\nval: images/val\n"
              "kpt_shape: [21, 3]\nflip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]\nnames: {0: hand}\n")
    (root / "hand_pose.yaml").write_text(config)
    preview = root / "preview";preview.mkdir(exist_ok=True)
    gallery(preview, samples)
    overview = []
    for label in LABELS:
        selected = sorted([r for r in samples if r["action_label"] == label and r["pose_split"] == "train"],
                          key=lambda row: (row["prediction_origin"] != "new", rank(row["sample_id"])))[:3]
        tiles = [render(cv2.imread(str(root / row["image"])), row["hands"], f"{label} {row['prediction_origin']} f{row['frame']}") for row in selected]
        tiles.extend(np.zeros((240, 320, 3), np.uint8) for _ in range(3 - len(tiles)))
        overview.append(np.concatenate(tiles, axis=1))
    cv2.imwrite(str(preview / "overview.jpg"), np.concatenate(overview), [cv2.IMWRITE_JPEG_QUALITY, 92])
    by_segment = defaultdict(list)
    for i, row in enumerate(rows):by_segment[row["segment_id"]].append(i)
    sequences = []
    for label in ("G01", "G02", "G08", "G09"):
        groups = [items for items in by_segment.values() if rows[items[0]]["action_label"] == label and rows[items[0]]["pose_split"] == "train"]
        groups.sort(key=lambda items: rank(str(rows[items[0]]["segment_id"])))
        for items in groups[:2]:
            selected = [items[int(index)] for index in np.rint(np.linspace(0, len(items) - 1, 6))]
            sequences.append(np.concatenate([render(cv2.imread(str(frame_path(args, rows[i]))), annotations[i],
                f"{label} f{rows[i]['frame']} hands={len(annotations[i])}") for i in selected], axis=1))
    cv2.imwrite(str(preview / "click_sequences.jpg"), np.concatenate(sequences), [cv2.IMWRITE_JPEG_QUALITY, 92])
    difficult = [i for i, row in enumerate(rows) if row["action_label"] in {"G01", "G02", "G08", "G09"}
                 and (quality_rows[i]["review_flags"] or not annotations[i])]
    difficult.sort(key=lambda i: rank(f"difficult:{rows[i]['video']}:{rows[i]['frame']}"))
    cells = [render(cv2.imread(str(frame_path(args, rows[i]))), annotations[i],
                    f"{rows[i]['action_label']} f{rows[i]['frame']} {'EXCLUDED' if not annotations[i] else 'REVIEW'}") for i in difficult[:12]]
    cells.extend(np.zeros((240, 320, 3), np.uint8) for _ in range(12 - len(cells)))
    cv2.imwrite(str(preview / "needs_review.jpg"), np.concatenate([np.concatenate(cells[i:i + 3], axis=1) for i in range(0, len(cells), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    counts = {split: dict(Counter(row["action_label"] for row in samples if row["pose_split"] == split)) for split in ("train", "val")}
    report = {"status": "complete", "purpose": "expanded pose pseudo-label dataset; not manually corrected truth",
              "requested_frames": len(rows), "new_teacher_frames": metadata["new_frames"], "reused_teacher_frames": metadata["reused_frames"],
              "quality": dict(per_reason), "exported_images": len(samples),
              "exported_counts": {split: sum(counts[split].values()) for split in counts}, "per_action_counts": counts,
              "prediction_origins_exported": dict(Counter(row["prediction_origin"] for row in samples)),
              "baseline_samples_retained": sum(row["baseline_sample"] for row in samples),
              "baseline_samples_total": len(mandatory), "exact_image_duplicates_skipped": dict(duplicates),
              "pose_train_groups": plan["pose_train_groups"], "pose_val_groups": plan["pose_val_groups"],
              "outer_action_val_images_opened": False, "test_images_opened": False,
              "action_label_source": "original IPN segment annotations; sampling and inspection metadata only; not frame-level click state",
              "keypoint_source": "MediaPipe 0.10.35 IMAGE pseudo labels; (x,y,in_frame) not measured depth or manual occlusion truth",
              "hand_annotation_format": "YOLO class=0 hand, bbox xywh, 21*(x,y,visibility); 68 values per hand",
              "teacher_cache_sha256": metadata["data_sha256"], "manifest_sha256": sha256(root / "sample_manifest.jsonl"),
              "export_code_sha256": sha256(Path(__file__)), "model_training_started": False,
              "public_replay_included": False, "coordinate_quality_is_not_action_accuracy": True}
    write_json(root / "dataset_audit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/ipn_pose_expanded_20261201"))
    parser.add_argument("--frames", type=Path, default=Path("data/ipn_frames"))
    parser.add_argument("--baseline-audit", type=Path, default=Path("artifacts/ipn/pose_domain_trial/domain_audit.json"))
    export(parser.parse_args())
