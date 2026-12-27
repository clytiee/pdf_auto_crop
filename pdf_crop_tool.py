# -*- coding: utf-8 -*-
"""
PDF 自动裁边工具（带图形界面）

功能：
- 自动检测每一页实际内容的包围盒，裁掉四周多余白边；
- 可分别定义裁边后上 / 下 / 左 / 右的留白边距（单位：毫米 mm）；
- 可选开启清晰度增强（对比度拉伸 + 轻度锐化），默认关闭。

依赖：pymupdf、pillow、numpy
运行：python pdf_crop_tool.py
"""

import argparse
import io
import json
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pymupdf
from PIL import Image, ImageOps, ImageFilter

# ---------- 检测参数（一般无需改动） ----------
DARK_THRESH = 210      # 灰度低于此值视为内容像素（0 黑，255 白）
RATIO = 0.003          # 一行 / 一列中暗像素占比超过该值才算“有内容”
RENDER_DPI = 200       # 无嵌入图片的纯文本页，按此分辨率渲染检测
JPEG_QUALITY = 95

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
DEFAULT_CONFIG = {"top": 8.0, "bottom": 8.0, "left": 8.0, "right": 8.0,
                  "enhance": False, "mode": "white", "unify": False}


def load_config():
    """读取上次在界面里保存的边距设置；缺失或损坏时回落默认值。"""
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key in DEFAULT_CONFIG:
            if key in data:
                cfg[key] = data[key]
    except Exception:  # noqa: BLE001
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass


def default_output_path(src_path):
    """默认输出：同目录 原名_裁白边.pdf；已存在时追加序号，避免覆盖。"""
    base, ext = os.path.splitext(src_path)
    candidate = f"{base}_裁白边{ext}"
    n = 1
    while os.path.exists(candidate):
        candidate = f"{base}_裁白边({n}){ext}"
        n += 1
    return candidate


def _detect_bbox(gray: np.ndarray):
    """根据行列暗像素占比，返回内容包围盒 (x0, y0, x1, y1)；无内容返回 None。"""
    dark = gray < DARK_THRESH
    cols = np.where(dark.mean(axis=0) > RATIO)[0]
    rows = np.where(dark.mean(axis=1) > RATIO)[0]
    if len(cols) == 0 or len(rows) == 0:
        return None
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


def _load_page_image(page, doc):
    """提取页面主图；无嵌入图时渲染整页。返回 (PIL.Image, dpi)。"""
    imgs = page.get_images(full=True)
    if imgs:
        xref = imgs[0][0]
        rects = page.get_image_rects(xref)
        data = doc.extract_image(xref)["image"]
        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        if rects and rects[0].width > 0:
            dpi = w / (rects[0].width / 72.0)
        else:
            dpi = RENDER_DPI
        return im, dpi
    # 纯文本页：渲染为图片再裁
    pix = page.get_pixmap(dpi=RENDER_DPI)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return im, RENDER_DPI


def _otsu_and_paper(gray):
    """返回 (Otsu 阈值, 纸色亮度峰值)。用于非白纸（泛黄古籍、灰底扫描）场景。"""
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    total = gray.size
    idx = np.arange(256)
    wB = np.cumsum(hist)
    mB = np.cumsum(hist * idx)
    sum_all = mB[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (sum_all / total * wB - mB) ** 2 / (wB * (total - wB))
    t = int(np.nan_to_num(between).argmax())
    paper = int(np.argmax(hist[t:])) + t
    # 页面以浅色纸为主、墨迹很少时 Otsu 会贴到纸色上，改用固定偏移保证阈值有效
    if paper - t < 20:
        t = max(0, paper - 45)
    return t, paper


def _paper_span(gray, t, paper):
    """
    用「纸色掩码」求纸面范围，自动排除扫描黑边/拍照背景。
    返回 (x0, y0, x1, y1)，右/下为开区间。
    """
    mask = gray >= (t + paper) / 2.0
    col_p, row_p = mask.mean(axis=0), mask.mean(axis=1)
    xs = np.where(col_p > 0.5)[0]
    ys = np.where(row_p > 0.5)[0]
    if len(xs) < 2 or len(ys) < 2:
        h, w = gray.shape
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _axis_bounds(prof, min_span, ratios):
    """在投影曲线上取「长直线」张成的边界；多档阈值取跨度最大者。"""
    best, best_span = None, 0
    for r in ratios:
        idx = np.where(prof > r)[0]
        if len(idx) < 2:
            continue
        span = int(idx.max() - idx.min())
        if span < min_span or span <= best_span:
            continue
        best_span = span
        best = (int(idx.min()), int(idx.max()) + 1)
    return best


def _skip_dark_edges(prof, limit, low=0.2):
    """跳过与边缘相连的暗带/污迹，返回有效区间 [start, end)。

    扫描切边、纸边阴影的投影占比会比正常留白高得多（0.3~1.0），
    留着它会被当成版框线，白边就永远裁不掉。
    """
    n = len(prof)
    limit = max(2, min(limit, n // 3))
    start = 0
    while start < limit and prof[start] > low:
        start += 1
    end = n
    while end > n - limit and prof[end - 1] > low:
        end -= 1
    return start, end


def _detect_bbox_paper(gray):
    """
    非白纸页面（古籍、泛黄/灰底扫描件）的内容包围盒：
    纸色自适应阈值 + 纸面范围 + 版框长直线（横向/纵向交替校验）。
    """
    t, paper = _otsu_and_paper(gray)
    vx0, vy0, vx1, vy1 = _paper_span(gray, t, paper)
    sub = gray[vy0:vy1, vx0:vx1]
    if sub.size == 0:
        return None
    h, w = sub.shape
    if h < 8 or w < 8:
        return None

    ink = sub < t

    # 先剔除贴边黑带（扫描切边），否则会被当成版框横线，白边就永远裁不掉
    ry0, ry1 = _skip_dark_edges(ink.mean(axis=1), int(h * 0.05))
    rx0, rx1 = _skip_dark_edges(ink.mean(axis=0), int(w * 0.05))
    if (ry1 - ry0) < h * 0.3 or (rx1 - rx0) < w * 0.3:
        ry0, ry1, rx0, rx1 = 0, h, 0, w
    core = ink[ry0:ry1, rx0:rx1]
    ch, cw = core.shape

    # 竖线被页首页尾白边截断，占比天然偏低；横线在框内几乎全暗，用更严的阈值
    col_ratios = (0.7, 0.55, 0.4, 0.3, 0.25)
    row_ratios = (0.95, 0.85, 0.7, 0.55, 0.45)

    xb = _axis_bounds(core.mean(axis=0), cw * 0.4, col_ratios)
    yb = None
    if xb:
        # 只在左右框内统计行，纸边污迹在框内占比很低，不会被误认成横线
        yb = _axis_bounds(core[:, xb[0]:xb[1]].mean(axis=1), ch * 0.4, row_ratios)
    if yb:
        xb2 = _axis_bounds(core[yb[0]:yb[1], :].mean(axis=0), cw * 0.4, col_ratios)
        if xb2:
            xb = xb2

    # 只认到单边（例如一方框线印得极淡）时，用另一轴的框线加上框内墨迹补出缺的那一维。
    # 阈值取 2%：版框内的字列远高于此，而贴边的淡污迹、扫描虚边通常不到 1%
    if yb is None:
        yb = _axis_bounds(core.mean(axis=1), ch * 0.4, row_ratios)
    if xb is None and yb:
        cols = np.where(core[yb[0]:yb[1], :].mean(axis=0) > 0.02)[0]
        if len(cols):
            xb = (int(cols.min()), int(cols.max()) + 1)
    if yb is None and xb:
        rows = np.where(core[:, xb[0]:xb[1]].mean(axis=1) > 0.02)[0]
        if len(rows):
            yb = (int(rows.min()), int(rows.max()) + 1)

    if xb and yb:
        bx0, by0 = rx0 + xb[0], ry0 + yb[0]
        bx1, by1 = rx0 + xb[1], ry0 + yb[1]
    else:
        # 无完整版框时回落到所有墨迹（含残字、批注），阈值放宽到纸色与墨色之间
        soft = sub < (t + (paper - t) * 0.25)
        cols = np.where(soft.mean(axis=0) > 0.004)[0]
        rows = np.where(soft.mean(axis=1) > 0.004)[0]
        if len(cols) == 0 or len(rows) == 0:
            return None
        bx0, by0 = int(cols.min()), int(rows.min())
        bx1, by1 = int(cols.max()) + 1, int(rows.max()) + 1

    # 兜底：结果明显过窄/过扁说明检测异常，退回纸面范围，宁可少裁不要裁坏
    if (bx1 - bx0) < w * 0.35 or (by1 - by0) < h * 0.35:
        return vx0, vy0, vx1, vy1

    return vx0 + bx0, vy0 + by0, vx0 + bx1, vy0 + by1


def _edge_color(im):
    """取页面四周像素的中位色，作为裁剪超出画布时的填充色。"""
    arr = np.array(im)
    edge = np.concatenate([
        arr[:8].reshape(-1, 3), arr[-8:].reshape(-1, 3),
        arr[:, :8].reshape(-1, 3), arr[:, -8:].reshape(-1, 3),
    ])
    return tuple(int(v) for v in np.median(edge, axis=0))


def _paper_color(im, gray, thr):
    """取纸面色（灰度高于阈值的像素中位色），用于抹掉纸外的扫描黑边。"""
    mask = gray >= thr
    if not mask.any():
        return (255, 255, 255)
    arr = np.array(im)
    return tuple(int(v) for v in np.median(arr[mask], axis=0))


def _mask_outside(im, box, fill, thr=None):
    """把 box 以外的区域涂成 fill（裁边时避免把扫描黑边带进来）。

    thr 给定时只涂「暗于 thr」的像素，保留纸面纹理与色差，不会把留白刷成一块死色。
    """
    x0, y0, x1, y1 = box
    arr = np.array(im).copy()
    h, w = arr.shape[:2]
    out = np.zeros((h, w), bool)
    out[:max(0, y0)] = True
    out[min(h, y1):] = True
    out[:, :max(0, x0)] = True
    out[:, min(w, x1):] = True
    if thr is not None:
        gray = np.array(im.convert("L"))
        out &= gray < thr
    if out.any():
        arr[out] = fill
    return Image.fromarray(arr)


def _crop_padded(im, left, top, width, height, fill):
    """按给定画布尺寸裁剪；超出原图的部分用 fill 补齐。"""
    canvas = Image.new("RGB", (width, height), fill)
    sx0, sy0 = max(0, left), max(0, top)
    sx1 = min(im.width, left + width)
    sy1 = min(im.height, top + height)
    if sx1 > sx0 and sy1 > sy0:
        canvas.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - left, sy0 - top))
    return canvas


def process_pdf(src_path, dst_path, margins_mm, enhance=False,
                mode="white", unify=False, on_progress=None):
    """
    逐页检测内容并裁边，导出新 PDF。

    :param src_path: 源 PDF 路径
    :param dst_path: 输出 PDF 路径
    :param margins_mm: (top, right, bottom, left) 留白边距，单位 mm
    :param enhance: 是否做对比度拉伸 + 锐化
    :param mode: "white" 普通白纸扫描件 / "paper" 古籍等非白纸扫描件
    :param unify: 整册统一页面尺寸（按全书最大裁切范围对齐，超出部分补纸色）
    :param on_progress: 回调 (done, total, page_label)
    """
    top_mm, right_mm, bottom_mm, left_mm = margins_mm
    src = pymupdf.open(src_path)
    out = pymupdf.open()
    total = src.page_count
    detect = _detect_bbox_paper if mode == "paper" else _detect_bbox

    # 第一遍：只算每页裁剪框，不保留图像，避免整册占满内存
    plans = []
    for index, page in enumerate(src):
        im, dpi = _load_page_image(page, doc=src)
        gray = np.array(im.convert("L"))
        h, w = gray.shape
        bbox = detect(gray)
        paper_box = None
        if mode == "paper":
            t, paper = _otsu_and_paper(gray)
            paper_box = _paper_span(gray, t, paper)
        if bbox is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            bx0, by0, bx1, by1 = bbox
            mt = top_mm / 25.4 * dpi
            mr = right_mm / 25.4 * dpi
            mb = bottom_mm / 25.4 * dpi
            ml = left_mm / 25.4 * dpi
            if mode == "paper" and not (
                    (bx1 - bx0) >= w * 0.97 and (by1 - by0) >= h * 0.97):
                # 古籍页常常一侧本就没有纸边，硬夹在原图内会吞掉留白、把扫描黑边留下；
                # 允许超出画布，由 _crop_padded 用纸色补齐。
                # 检测框几乎等于整页时（没识别出内容）仍按原样，不额外扩边
                x0 = int(bx0 - ml)
                y0 = int(by0 - mt)
                x1 = int(bx1 + mr)
                y1 = int(by1 + mb)
            else:
                x0 = max(0, int(bx0 - ml))
                y0 = max(0, int(by0 - mt))
                x1 = min(w, int(bx1 + mr))
                y1 = min(h, int(by1 + mb))
        plans.append({"box": (x0, y0, x1, y1), "size": (w, h), "dpi": dpi,
                      "paper_box": paper_box, "bbox": bbox})
        if on_progress:
            on_progress(index + 1, total, f"检测 {index + 1} / {total} 页")

    # 整册统一尺寸：取全书裁切框换算后的最大 pt 尺寸
    target_pt = None
    if unify and plans:
        target_pt = (max((p["box"][2] - p["box"][0]) / p["dpi"] * 72.0 for p in plans),
                     max((p["box"][3] - p["box"][1]) / p["dpi"] * 72.0 for p in plans))

    # 第二遍：逐页裁剪输出
    for index, page in enumerate(src):
        plan = plans[index]
        im, dpi = _load_page_image(page, doc=src)
        x0, y0, x1, y1 = plan["box"]

        # 古籍模式：纸面以外（扫描黑边）一律抹成纸色，避免裁进来
        crop_fill = None
        if plan.get("paper_box"):
            gray = np.array(im.convert("L"))
            t, paper = _otsu_and_paper(gray)
            fill = _paper_color(im, gray, (t + paper) / 2.0)
            im = _mask_outside(im, plan["paper_box"], fill)
            # 留白区（版框之外）只抹暗像素：扫描黑边、纸边阴影常落在这一圈，
            # 版框本身贴着 bbox，不会被碰到
            if plan.get("bbox"):
                im = _mask_outside(im, plan["bbox"], fill,
                                   thr=max(0.0, paper - 25.0))
            crop_fill = fill

        if target_pt:
            tw = max(1, int(round(target_pt[0] / 72.0 * dpi)))
            th = max(1, int(round(target_pt[1] / 72.0 * dpi)))
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            crop = _crop_padded(im, int(round(cx - tw / 2.0)),
                                int(round(cy - th / 2.0)), tw, th,
                                crop_fill or _edge_color(im))
        else:
            crop = _crop_padded(im, x0, y0, x1 - x0, y1 - y0,
                                crop_fill or _edge_color(im))

        if enhance:
            crop = ImageOps.autocontrast(crop, cutoff=1)
            crop = crop.filter(ImageFilter.UnsharpMask(radius=1.5, percent=130, threshold=2))

        cw, ch = crop.size
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
        buf.seek(0)

        # 新页面尺寸（pt）= 裁剪像素 / dpi * 72
        page_w = cw / dpi * 72.0
        page_h = ch / dpi * 72.0
        new = out.new_page(width=page_w, height=page_h)
        new.insert_image(new.rect, stream=buf.getvalue())

        if on_progress:
            on_progress(index + 1, total, f"裁剪 {index + 1} / {total} 页")

    out.save(dst_path, garbage=4, deflate=True)
    out.close()
    src.close()


# ---------- 图形界面 ----------
def _center_window(win):
    """把窗口摆到屏幕中央：tkinter 不指定 geometry 时会落在左上角。"""
    win.update_idletasks()
    w, h = win.winfo_width(), win.winfo_height()
    if w <= 1 or h <= 1:
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    x = max(0, (sw - w) // 2)
    y = max(0, (sh - h) // 2)
    win.geometry(f"+{x}+{y}")


class App(tk.Tk):
    def __init__(self, initial_src=None):
        super().__init__()
        self.title("PDF 自动裁边工具")
        self.resizable(False, False)

        cfg = load_config()
        self.src_var = tk.StringVar()
        self.dst_var = tk.StringVar()
        self.m_top = tk.StringVar(value=str(cfg["top"]))
        self.m_bottom = tk.StringVar(value=str(cfg["bottom"]))
        self.m_left = tk.StringVar(value=str(cfg["left"]))
        self.m_right = tk.StringVar(value=str(cfg["right"]))
        self.enhance_var = tk.BooleanVar(value=bool(cfg["enhance"]))
        self.mode_var = tk.StringVar(value=cfg.get("mode", "white"))
        self.unify_var = tk.BooleanVar(value=bool(cfg.get("unify", False)))
        self.running = False

        self._build_widgets()
        _center_window(self)

        if initial_src and os.path.isfile(initial_src):
            self.src_var.set(initial_src)
            self.dst_var.set(default_output_path(initial_src))

    def _build_widgets(self):
        pad = {"padx": 8, "pady": 6}
        frm = ttk.Frame(self)
        frm.grid(row=0, column=0, **pad)

        # 输入文件
        ttk.Label(frm, text="输入 PDF：").grid(row=0, column=0, sticky="e")
        ttk.Entry(frm, textvariable=self.src_var, width=52).grid(row=0, column=1)
        ttk.Button(frm, text="浏览…", command=self._browse_src).grid(row=0, column=2, padx=4)

        # 输出文件
        ttk.Label(frm, text="输出 PDF：").grid(row=1, column=0, sticky="e")
        ttk.Entry(frm, textvariable=self.dst_var, width=52).grid(row=1, column=1)
        ttk.Button(frm, text="浏览…", command=self._browse_dst).grid(row=1, column=2, padx=4)

        # 边距设置
        margin_box = ttk.LabelFrame(frm, text="裁边后留白边距（毫米 mm）")
        margin_box.grid(row=2, column=0, columnspan=3, sticky="we", **pad)

        ttk.Label(margin_box, text="上：").grid(row=0, column=0, padx=4)
        ttk.Entry(margin_box, textvariable=self.m_top, width=8).grid(row=0, column=1)
        ttk.Label(margin_box, text="下：").grid(row=0, column=2, padx=4)
        ttk.Entry(margin_box, textvariable=self.m_bottom, width=8).grid(row=0, column=3)
        ttk.Label(margin_box, text="左：").grid(row=0, column=4, padx=4)
        ttk.Entry(margin_box, textvariable=self.m_left, width=8).grid(row=0, column=5)
        ttk.Label(margin_box, text="右：").grid(row=0, column=6, padx=4)
        ttk.Entry(margin_box, textvariable=self.m_right, width=8).grid(row=0, column=7)
        ttk.Button(margin_box, text="四边相同", command=self._sync_margins).grid(row=0, column=8, padx=8)

        # 模式
        mode_box = ttk.LabelFrame(frm, text="页面类型")
        mode_box.grid(row=3, column=0, columnspan=3, sticky="we", **pad)
        ttk.Radiobutton(mode_box, text="普通扫描件（白纸黑字）", value="white",
                        variable=self.mode_var).grid(row=0, column=0, padx=4, sticky="w")
        ttk.Radiobutton(mode_box, text="古籍 / 非白纸扫描件（按版框裁）", value="paper",
                        variable=self.mode_var).grid(row=0, column=1, padx=4, sticky="w")
        ttk.Checkbutton(mode_box, text="整册统一尺寸", variable=self.unify_var).grid(
            row=1, column=0, columnspan=2, padx=4, pady=2, sticky="w")

        # 选项
        opt_box = ttk.Frame(frm)
        opt_box.grid(row=4, column=0, columnspan=3, sticky="we", **pad)
        ttk.Checkbutton(opt_box, text="清晰度增强（对比度 + 锐化，默认关闭）",
                        variable=self.enhance_var).grid(row=0, column=0, sticky="w")

        # 进度
        self.progress = ttk.Progressbar(frm, mode="determinate", length=460)
        self.progress.grid(row=5, column=0, columnspan=3, **pad)
        self.status = ttk.Label(frm, text="就绪", foreground="#555")
        self.status.grid(row=6, column=0, columnspan=3)

        # 开始按钮
        self.start_btn = ttk.Button(frm, text="开始裁边", command=self._start)
        self.start_btn.grid(row=7, column=0, columnspan=3, **pad)

    def _browse_src(self):
        path = filedialog.askopenfilename(
            title="选择 PDF", filetypes=[("PDF 文件", "*.pdf")])
        if not path:
            return
        self.src_var.set(path)
        if not self.dst_var.get():
            self.dst_var.set(default_output_path(path))

    def _browse_dst(self):
        path = filedialog.asksaveasfilename(
            title="保存为", defaultextension=".pdf", filetypes=[("PDF 文件", "*.pdf")])
        if path:
            self.dst_var.set(path)

    def _sync_margins(self):
        val = self.m_top.get()
        self.m_bottom.set(val)
        self.m_left.set(val)
        self.m_right.set(val)

    def _parse_margins(self):
        vals = []
        for name, var in (("上", self.m_top), ("下", self.m_bottom),
                          ("左", self.m_left), ("右", self.m_right)):
            try:
                v = float(var.get())
                if v < 0:
                    raise ValueError
                vals.append(v)
            except ValueError:
                raise ValueError(f"边距“{name}”需为不小于 0 的数字")
        # 顺序：上, 右, 下, 左
        return vals[0], vals[3], vals[1], vals[2]

    def _start(self):
        if self.running:
            return
        src = self.src_var.get().strip()
        dst = self.dst_var.get().strip()
        if not src or not os.path.isfile(src):
            messagebox.showwarning("提示", "请先选择有效的输入 PDF 文件。")
            return
        if not dst:
            messagebox.showwarning("提示", "请填写输出 PDF 路径。")
            return
        try:
            margins = self._parse_margins()
        except ValueError as e:
            messagebox.showwarning("提示", str(e))
            return

        # 记住本次设置，供右键菜单「一键裁边」直接复用
        top, right, bottom, left = margins
        mode = self.mode_var.get()
        unify = self.unify_var.get()
        save_config({"top": top, "right": right, "bottom": bottom, "left": left,
                     "enhance": self.enhance_var.get(),
                     "mode": mode, "unify": unify})

        self.running = True
        self.start_btn.config(state="disabled")
        self.progress.config(value=0, maximum=100)
        self.status.config(text="处理中…")

        def worker():
            try:
                def on_progress(done, total, label):
                    self.after(0, self._update_progress, done, total, label)

                process_pdf(src, dst, margins,
                            enhance=self.enhance_var.get(),
                            mode=mode, unify=unify,
                            on_progress=on_progress)
                self.after(0, self._done, True, "")
            except Exception as e:  # noqa: BLE001
                self.after(0, self._done, False, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress(self, done, total, label):
        self.progress.config(maximum=total, value=done)
        self.status.config(text=label)

    def _done(self, ok, err):
        self.running = False
        self.start_btn.config(state="normal")
        if ok:
            self.status.config(text="完成")
            if messagebox.askyesno("完成", "裁边完成，是否打开输出文件所在文件夹？"):
                os.startfile(os.path.dirname(os.path.abspath(self.dst_var.get())))
        else:
            self.status.config(text="失败")
            messagebox.showerror("出错", err)


# ---------- 右键菜单「一键裁边」模式 ----------
class QuickRunner(tk.Tk):
    """无控制台调用时，用一个轻量进度窗显示处理状态并在结束时弹结果。"""

    def __init__(self, src_path):
        super().__init__()
        self.title("PDF 自动裁边")
        self.resizable(False, False)
        self.src_path = src_path
        self.dst_path = default_output_path(src_path)

        cfg = load_config()
        self.margins = (cfg["top"], cfg["right"], cfg["bottom"], cfg["left"])
        self.enhance = bool(cfg["enhance"])
        self.mode = cfg.get("mode", "white")
        self.unify = bool(cfg.get("unify", False))

        frm = ttk.Frame(self)
        frm.grid(row=0, column=0, padx=12, pady=10)
        ttk.Label(frm, text=f"正在裁边：{os.path.basename(src_path)}").grid(
            row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(frm, mode="determinate", length=340)
        self.progress.grid(row=1, column=0, pady=6)
        self.status = ttk.Label(frm, text="准备中…", foreground="#555")
        self.status.grid(row=2, column=0, sticky="w")

        _center_window(self)
        self.after(100, self._start)

    def _start(self):
        def worker():
            try:
                def on_progress(done, total, label):
                    self.after(0, self._update, done, total, label)

                process_pdf(self.src_path, self.dst_path, self.margins,
                            enhance=self.enhance, mode=self.mode,
                            unify=self.unify, on_progress=on_progress)
                self.after(0, self._done, True, "")
            except Exception as e:  # noqa: BLE001
                self.after(0, self._done, False, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _update(self, done, total, label):
        self.progress.config(maximum=total, value=done)
        self.status.config(text=label)

    def _done(self, ok, err):
        self.withdraw()  # 先收起进度窗，再弹结果，避免焦点错乱
        try:
            if ok:
                if messagebox.askyesno(
                        "裁边完成",
                        f"已生成：\n{self.dst_path}\n\n是否打开所在文件夹？"):
                    os.startfile(os.path.dirname(os.path.abspath(self.dst_path)))
            else:
                messagebox.showerror("裁边失败", err)
        finally:
            self.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="PDF 自动裁边工具")
    parser.add_argument("file", nargs="?", help="要处理的 PDF（可选）")
    parser.add_argument("--quick", action="store_true",
                        help="按上次保存的边距直接裁边，输出到源文件同目录")
    parser.add_argument("-o", "--output", help="指定输出路径（配合 --quick 使用）")
    parser.add_argument("--mode", choices=("white", "paper"), default=None,
                        help="white=普通白纸扫描件；paper=古籍/非白纸扫描件（按版框裁）")
    parser.add_argument("--unify", action="store_true", help="整册统一页面尺寸")
    args = parser.parse_args(argv)

    if args.quick:
        if not args.file or not os.path.isfile(args.file):
            messagebox.showerror("参数错误", "未找到要处理的 PDF 文件。")
            return 1
        runner = QuickRunner(args.file)
        if args.output:
            runner.dst_path = args.output
        if args.mode:
            runner.mode = args.mode
        if args.unify:
            runner.unify = True
        runner.mainloop()
        return 0

    App(initial_src=args.file).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
