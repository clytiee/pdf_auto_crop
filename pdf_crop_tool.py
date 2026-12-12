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

import io
import os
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


def process_pdf(src_path, dst_path, margins_mm, enhance=False, on_progress=None):
    """
    逐页检测内容并裁边，导出新 PDF。

    :param src_path: 源 PDF 路径
    :param dst_path: 输出 PDF 路径
    :param margins_mm: (top, right, bottom, left) 留白边距，单位 mm
    :param enhance: 是否做对比度拉伸 + 锐化
    :param on_progress: 回调 (done, total, page_label)
    """
    top_mm, right_mm, bottom_mm, left_mm = margins_mm
    src = pymupdf.open(src_path)
    out = pymupdf.open()
    total = src.page_count

    for index, page in enumerate(src):
        im, dpi = _load_page_image(page, doc=src)
        gray = np.array(im.convert("L"))
        h, w = gray.shape

        bbox = _detect_bbox(gray)
        if bbox is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            bx0, by0, bx1, by1 = bbox
            # mm -> 像素（按本图等效 dpi 换算）
            mt = top_mm / 25.4 * dpi
            mr = right_mm / 25.4 * dpi
            mb = bottom_mm / 25.4 * dpi
            ml = left_mm / 25.4 * dpi
            x0 = max(0, int(bx0 - ml))
            y0 = max(0, int(by0 - mt))
            x1 = min(w, int(bx1 + mr))
            y1 = min(h, int(by1 + mb))

        crop = im.crop((x0, y0, x1, y1))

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
            on_progress(index + 1, total, f"第 {index + 1} / {total} 页")

    out.save(dst_path, garbage=4, deflate=True)
    out.close()
    src.close()


# ---------- 图形界面 ----------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PDF 自动裁边工具")
        self.resizable(False, False)

        self.src_var = tk.StringVar()
        self.dst_var = tk.StringVar()
        self.m_top = tk.StringVar(value="8")
        self.m_bottom = tk.StringVar(value="8")
        self.m_left = tk.StringVar(value="8")
        self.m_right = tk.StringVar(value="8")
        self.enhance_var = tk.BooleanVar(value=False)
        self.running = False

        self._build_widgets()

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

        # 选项
        opt_box = ttk.Frame(frm)
        opt_box.grid(row=3, column=0, columnspan=3, sticky="we", **pad)
        ttk.Checkbutton(opt_box, text="清晰度增强（对比度 + 锐化，默认关闭）",
                        variable=self.enhance_var).grid(row=0, column=0, sticky="w")

        # 进度
        self.progress = ttk.Progressbar(frm, mode="determinate", length=460)
        self.progress.grid(row=4, column=0, columnspan=3, **pad)
        self.status = ttk.Label(frm, text="就绪", foreground="#555")
        self.status.grid(row=5, column=0, columnspan=3)

        # 开始按钮
        self.start_btn = ttk.Button(frm, text="开始裁边", command=self._start)
        self.start_btn.grid(row=6, column=0, columnspan=3, **pad)

    def _browse_src(self):
        path = filedialog.askopenfilename(
            title="选择 PDF", filetypes=[("PDF 文件", "*.pdf")])
        if not path:
            return
        self.src_var.set(path)
        if not self.dst_var.get():
            base, ext = os.path.splitext(path)
            self.dst_var.set(f"{base}_裁白边{ext}")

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


if __name__ == "__main__":
    App().mainloop()
