"""Render a fixed, auditable set of test examples with ground truth and predictions."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "client"))

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/gesture_yolo"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/qualitative.jpg"))
    args = parser.parse_args()
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics import YOLO
    from control import CLASSES

    torch.set_num_threads(4)
    model = YOLO(str(args.weights))
    records = [json.loads(row) for row in (args.data / "manifest.jsonl").read_text().splitlines()]
    selected = []
    for name in CLASSES:
        selected.extend(sorted((r for r in records if r["split"] == "test" and r["primary_gesture"] == name),
                               key=lambda r: r["image"])[:1])
    idle = sorted((r for r in records if r["split"] == "test" and r["primary_gesture"] == "no_gesture"),
                  key=lambda r: r["image"])
    selected.append(idle[1])
    cell_w, cell_h = 580, 350
    sheet = Image.new("RGB", (cell_w * 2, cell_h * 3), "white")
    font_file = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_file), 22) if font_file.exists() else ImageFont.load_default()
    predictions = []
    for index, record in enumerate(selected):
        path = args.data / "images/test" / record["image"]
        image = Image.open(path).convert("RGB")
        width, height = image.size
        draw = ImageDraw.Draw(image)
        label = args.data / "labels/test" / (path.stem + ".txt")
        truth = []
        for line in label.read_text().splitlines():
            class_id, x, y, w, h = map(float, line.split())
            box = ((x - w / 2) * width, (y - h / 2) * height,
                   (x + w / 2) * width, (y + h / 2) * height)
            draw.rectangle(box, outline="#25c46b", width=3)
            truth.append({"class": CLASSES[int(class_id)], "box_xyxy": box})
        result = model.predict(str(path), imgsz=args.imgsz, device="cpu", conf=0.60, verbose=False)[0]
        predicted = []
        for x1, y1, x2, y2, confidence, class_id in result.boxes.data.tolist():
            name = result.names[int(class_id)]
            draw.rectangle((x1, y1, x2, y2), outline="#ed6a24", width=2)
            text = f"{name} {confidence:.2f}"
            bounds = draw.textbbox((0, 0), text, font=font, stroke_width=1)
            label_x = max(0, min(x1, width - (bounds[2] - bounds[0]) - 3))
            draw.text((label_x, max(0, y1 - 24)), text, fill="#ed6a24", font=font,
                      stroke_width=1, stroke_fill="white")
            predicted.append({"class": name, "confidence": confidence, "box_xyxy": [x1, y1, x2, y2]})
        image.thumbnail((cell_w - 20, cell_h - 45))
        col, row = index % 2, index // 2
        x = col * cell_w + (cell_w - image.width) // 2
        y = row * cell_h + 35
        sheet.paste(image, (x, y))
        ImageDraw.Draw(sheet).text((col * cell_w + 12, row * cell_h + 8),
                                  f"{record['primary_gesture']} | {path.stem[:12]}", fill="black", font=font)
        predictions.append({"image": path.name, "primary": record["primary_gesture"],
                            "ground_truth": truth, "predictions": predicted})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=94)
    args.output.with_suffix(".json").write_text(json.dumps({
        "selection": "First test filename per primary gesture plus the second no_gesture filename, lexicographically sorted",
        "confidence": 0.60, "weights": str(args.weights), "imgsz": args.imgsz,
        "examples": predictions}, indent=2) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
