"""Defect viewer: ground truth vs. two detection results. Needs: pip install pillow"""
import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

# Layout of a "bbox" list in your JSON: "xywh" (COCO), "xyxy" or "cxcywh"
BBOX_FORMAT = "xywh"

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
NAME_KEYS = ("file_name", "filename", "image", "image_name", "image_path", "imagePath", "img")
VALUE_KEYS = ("score", "confidence", "conf", "value", "defect_value", "severity")
GREEN, ORANGE = "#4ade80", "#fbbf24"
BG, PANEL, FG = "#15181d", "#1e232b", "#eef1f5"
LABEL_SPACE = 60  # room on the right of each image for values


def key_of(name):
    return Path(str(name).replace("\\", "/")).stem.lower()


def to_xyxy(v, fmt):
    a, b, c, d = map(float, v)
    if fmt == "xywh":
        return a, b, a + c, b + d
    if fmt == "cxcywh":
        return a - c / 2, b - d / 2, a + c / 2, b + d / 2
    return min(a, c), min(b, d), max(a, c), max(b, d)


def get_box(node):
    """Return (x1, y1, x2, y2) if this dict describes a box, else None."""
    for key, fmt in (("bbox", BBOX_FORMAT), ("xywh", "xywh"), ("xyxy", "xyxy"), ("box", "xyxy")):
        v = node.get(key)
        if isinstance(v, list) and len(v) == 4:
            return to_xyxy(v, fmt)
        if isinstance(v, dict):
            return get_box(v)
    for keys, fmt in ((("x1", "y1", "x2", "y2"), "xyxy"), (("xmin", "ymin", "xmax", "ymax"), "xyxy"),
                      (("x", "y", "width", "height"), "xywh"), (("x", "y", "w", "h"), "xywh")):
        if all(k in node for k in keys):
            return to_xyxy([node[k] for k in keys], fmt)
    for key in ("points", "polygon", "segmentation"):
        v = node.get(key)
        if isinstance(v, list) and v:
            if isinstance(v[0], list) and v[0] and isinstance(v[0][0], (int, float)) and len(v[0]) > 2:
                v = [n for part in v for n in part]  # COCO polygons
            if isinstance(v[0], (int, float)):
                v = list(zip(v[0::2], v[1::2]))
            xs, ys = [p[0] for p in v], [p[1] for p in v]
            return min(xs), min(ys), max(xs), max(ys)
    return None


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def id_map(data):
    """COCO style: image id -> file name."""
    if isinstance(data, dict) and isinstance(data.get("images"), list):
        return {i["id"]: i["file_name"] for i in data["images"]
                if isinstance(i, dict) and "id" in i and "file_name" in i}
    return {}


def load_boxes(data, ids, stems):
    """Walk any common JSON layout. Returns {image stem: [(box, value), ...]}."""
    out = {}

    def add(name, box, value):
        out.setdefault(key_of(name), []).append((box, value))

    def walk(node, name, value=None):
        if isinstance(node, dict):
            own = next((node[k] for k in NAME_KEYS if isinstance(node.get(k), str)), None)
            if own is None and "image_id" in node:
                own = ids.get(node["image_id"], node["image_id"])
            name = own if own is not None else name
            value = next((node[k] for k in VALUE_KEYS if isinstance(node.get(k), (int, float))), None)
            box = get_box(node)
            if box and name is not None:
                add(name, box, value)
                return
            for k, child in node.items():
                if k in ("images", "categories", "info", "licenses"):
                    continue
                is_image = Path(k).suffix.lower() in IMAGE_EXT or k.lower() in stems
                walk(child, k if is_image else name)
        elif isinstance(node, list):
            if name is not None and len(node) == 4 and all(isinstance(n, (int, float)) for n in node):
                add(name, to_xyxy(node, BBOX_FORMAT), None)
            else:
                for child in node:
                    walk(child, name)

    walk(data, None)
    return out


def dashed_rect(draw, box, color, dash=8, gap=5, width=3):
    x1, y1, x2, y2 = box
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = math.dist(a, b)
        t = 0
        while t < length:
            u = min(t + dash, length)
            draw.line([tuple(a[i] + (b[i] - a[i]) * s / length for i in (0, 1)) for s in (t, u)],
                      fill=color, width=width)
            t += dash + gap


def render(image, gt, det, size, zoom=1.0, center=(0.5, 0.5)):
    """Scale the image into size and draw boxes. Values go to the right of detection boxes."""
    w, h = image.size
    area_w, area_h = max(size[0] - LABEL_SPACE, 50), max(size[1], 50)
    scale = min(area_w / w, area_h / h) * zoom
    vw, vh = min(w, area_w / scale), min(h, area_h / scale)  # visible part of the image
    left = min(max(center[0] * w - vw / 2, 0), w - vw)
    top = min(max(center[1] * h - vh / 2, 0), h - vh)
    sw, sh = max(1, int(vw * scale)), max(1, int(vh * scale))
    view = image.resize((sw, sh), Image.NEAREST if scale > 3 else Image.LANCZOS,
                        box=(left, top, left + vw, top + vh))
    out = Image.new("RGB", (sw + LABEL_SPACE, sh), BG)
    out.info["view"] = (scale, (left + vw / 2) / w, (top + vh / 2) / h)
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    except OSError:
        try:
            font = ImageFont.truetype("arialbd.ttf", 14)
        except OSError:
            font = ImageFont.load_default()

    def scaled(box):
        fx, fy = (w, h) if max(box) <= 1.0 else (1, 1)  # 0-1 = normalized
        return ((box[0] * fx - left) * scale, (box[1] * fy - top) * scale,
                (box[2] * fx - left) * scale, (box[3] * fy - top) * scale)

    layer = ImageDraw.Draw(view)

    for box, _ in gt:
        layer.rectangle(scaled(box), outline=GREEN, width=3)
    used = []
    labels = []
    for box, value in sorted(det, key=lambda d: d[0][1]):
        b = scaled(box)
        dashed_rect(layer, b, ORANGE)
        if value is None or b[2] < 0 or b[0] > sw or b[3] < 0 or b[1] > sh:
            continue
        text = f"{value:.2f}"
        tw = draw.textlength(text, font=font)
        x = max(0, min(b[2] + 6, out.width - tw - 6))
        y = max(0, min(b[1], sh - 20))
        while any(abs(y - uy) < 20 and abs(x - ux) < 50 for ux, uy in used) and y < sh - 40:
            y += 20
        used.append((x, y))
        labels.append((x, y, tw, text))
    out.paste(view, (0, 0))
    for x, y, tw, text in labels:
        draw.rectangle((x, y, x + tw + 6, y + 19), fill=BG)
        draw.text((x + 3, y + 2), text, fill=ORANGE, font=font)
    return out


class Viewer(tk.Tk):
    def __init__(self, image_dir, gt_json, det_json, dark_json):
        super().__init__()
        self.title("Defect viewer")
        self.geometry("1300x750")
        self.configure(bg=BG)
        self.sources = {"images": image_dir, "gt": gt_json, "det": det_json, "dark": dark_json}
        self.paths, self.gt, self.det, self.dark = [], {}, {}, {}
        self.mode, self.image, self.job = "both", None, None
        self.zoom, self.center, self.scale = 1.0, (0.5, 0.5), 1.0
        self._build()
        self._load()

    def _load(self):
        """(Re)read the image folder and the three JSON files. Missing paths are skipped."""
        folder = Path(self.sources["images"])
        self.paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT) \
            if self.sources["images"] and folder.is_dir() else []
        stems = {p.stem.lower() for p in self.paths}
        raw, ids, results = {}, {}, {}
        for key in ("gt", "det", "dark"):
            path = self.sources[key]
            try:
                raw[key] = read_json(path) if path and Path(path).is_file() else []
                ids[key] = id_map(raw[key])
                results[key] = load_boxes(raw[key], {**ids.get("gt", {}), **ids[key]}, stems)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
                results[key] = {}
                messagebox.showerror("Cannot read JSON", f"{path}\n{e}")
        self.gt, self.det, self.dark = results["gt"], results["det"], results["dark"]
        for key, (button, label) in self.pickers.items():
            path = Path(self.sources[key])
            found = path.is_dir() if key == "images" else path.is_file()
            button.configure(text=f"{label}: {path.name if found else 'choose...'}")
        self.names.delete(0, "end")
        for p in self.paths:
            self.names.insert("end", p.name)
        self.image = None
        if self.paths:
            self.names.selection_set(0)
            self.names.focus_set()
            self._select()
        else:
            self._draw()

    def _choose(self, key):
        if key == "images":
            path = filedialog.askdirectory(title="Image folder")
        else:
            path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            self.sources[key] = path
            self._load()

    def _build(self):
        side = tk.Frame(self, bg=PANEL, width=250)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        legend = tk.Canvas(side, height=60, bg=PANEL, highlightthickness=0)
        legend.pack(side="bottom", fill="x", padx=8, pady=8)
        for y, color, dash, text in ((15, GREEN, None, "Ground truth"), (42, ORANGE, (4, 4), "Detection (dotted)")):
            legend.create_line(4, y, 44, y, fill=color, width=2, dash=dash)
            legend.create_text(54, y, text=text, fill=FG, anchor="w")

        self.pickers = {}
        for key, label in (("images", "Images"), ("gt", "Ground truth"),
                           ("det", "Detection"), ("dark", "Darkest")):
            button = tk.Button(side, anchor="w", bg=BG, fg=FG, padx=8, pady=4,
                               command=lambda k=key: self._choose(k))
            button.pack(side="top", fill="x", padx=8, pady=(8, 0))
            self.pickers[key] = (button, label)
        self.names = tk.Listbox(side, bg=PANEL, fg=FG, selectbackground="#2563a8", selectforeground=FG,
                                borderwidth=0, highlightthickness=0, activestyle="none",
                                exportselection=False)
        bar = ttk.Scrollbar(side, command=self.names.yview)
        self.names.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.names.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.names.bind("<<ListboxSelect>>", self._select)

        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        top = tk.Frame(main, bg=BG)
        top.pack(fill="x")
        self.buttons = {}
        for mode, text in (("both", "Overlay both"), ("gt", "Ground truth only"), ("det", "Defects only")):
            b = tk.Button(top, text=text, command=lambda m=mode: self._set_mode(m), padx=14, pady=6)
            b.pack(side="left", padx=(0, 8))
            self.buttons[mode] = b
        for text, factor in (("Fit", 0), ("Zoom out", 0.8), ("Zoom in", 1.25)):
            tk.Button(top, text=text, command=lambda f=factor: self._zoom(f), padx=10, pady=6,
                      bg=PANEL, fg=FG).pack(side="right", padx=(8, 0))
        self.status = tk.Label(main, bg=BG, fg=FG, anchor="w")
        self.status.pack(side="bottom", fill="x")
        panes = tk.Frame(main, bg=BG)
        panes.pack(fill="both", expand=True, pady=(10, 4))
        panes.rowconfigure(1, weight=1)
        self.titles, self.canvases = [], []
        for col in range(2):
            panes.columnconfigure(col, weight=1, uniform="pane")
            title = tk.Label(panes, bg=BG, fg=FG, font=("TkDefaultFont", 11, "bold"))
            title.grid(row=0, column=col)
            canvas = tk.Canvas(panes, bg=BG, highlightthickness=0)
            canvas.grid(row=1, column=col, sticky="nsew", padx=5)
            canvas.bind("<Configure>", self._schedule)
            canvas.bind("<MouseWheel>", lambda e: self._zoom(1.25 if e.delta > 0 else 0.8))
            canvas.bind("<Button-4>", lambda e: self._zoom(1.25))  # Linux wheel
            canvas.bind("<Button-5>", lambda e: self._zoom(0.8))
            canvas.bind("<ButtonPress-1>", self._grab)
            canvas.bind("<B1-Motion>", self._pan)
            self.titles.append(title)
            self.canvases.append(canvas)

    def _select(self, _=None):
        if not self.names.curselection():
            return
        self.path = self.paths[self.names.curselection()[0]]
        self.zoom, self.center = 1.0, (0.5, 0.5)
        try:
            with Image.open(self.path) as im:
                self.image = im.convert("RGB")
        except OSError as e:
            self.image = None
            messagebox.showerror("Cannot open image", f"{self.path.name}\n{e}")
        self._draw()

    def _zoom(self, factor):
        """factor 0 = fit to window. Both views zoom together."""
        self.zoom = min(max(self.zoom * factor, 1.0), 20.0) if factor else 1.0
        if self.zoom == 1.0:
            self.center = (0.5, 0.5)
        self._draw()

    def _grab(self, e):
        self.drag = (e.x, e.y)

    def _pan(self, e):
        if self.image is None:
            return
        dx, dy = e.x - self.drag[0], e.y - self.drag[1]
        self.drag = (e.x, e.y)
        w, h = self.image.size
        self.center = (self.center[0] - dx / (self.scale * w), self.center[1] - dy / (self.scale * h))
        self._draw()

    def _set_mode(self, mode):
        self.mode = mode
        self._draw()

    def _schedule(self, _=None):
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(80, self._draw)

    def _draw(self):
        self.job = None
        for m, b in self.buttons.items():
            b.configure(bg="#2563a8" if m == self.mode else PANEL, fg=FG)
        names = ("defect detection", "detection darkest")
        for canvas in self.canvases:
            canvas.delete("all")
        if self.image is None:
            self.status.configure(text="Choose an image folder and JSON files on the left.")
            return
        key = self.path.stem.lower()
        gt = self.gt.get(key, [])
        self.photos = []
        for name, title, canvas, source in zip(names, self.titles, self.canvases, (self.det, self.dark)):
            det = source.get(key, [])
            title.configure(text={"both": f"Ground truth + {name}", "gt": "Ground truth",
                                  "det": name.capitalize()}[self.mode])
            size = (canvas.winfo_width(), canvas.winfo_height())
            img = render(self.image, [] if self.mode == "det" else gt, [] if self.mode == "gt" else det, size,
                         self.zoom, self.center)
            self.scale, *center = img.info["view"]
            self.photos.append(ImageTk.PhotoImage(img))
            canvas.create_image(size[0] // 2, size[1] // 2, image=self.photos[-1])
        self.center = tuple(center)
        self.status.configure(text=f"{self.path.name}    Ground truth: {len(gt)}    "
                                   f"Detection: {len(self.det.get(key, []))}    "
                                   f"Darkest: {len(self.dark.get(key, []))}    Zoom: {self.zoom:.1f}x")


if __name__ == "__main__":
    # Optional: put your four paths here, or choose them in the app
    IMAGE_DIR = r"C:\path\to\input_images"
    GROUND_TRUTH_JSON = r"C:\path\to\ground_truth.json"
    DETECTION_JSON = r"C:\path\to\defect_detection.json"
    DARKEST_JSON = r"C:\path\to\defect_detection_darkest.json"

    app = Viewer(IMAGE_DIR, GROUND_TRUTH_JSON, DETECTION_JSON, DARKEST_JSON)
    app.mainloop()
