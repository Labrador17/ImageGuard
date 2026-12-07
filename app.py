"""Desktop and command-line entry point for ImageGuard."""

from __future__ import annotations

import argparse
import gc
import sys
import threading
import time
from pathlib import Path

import cv2

from detector import CopyMoveDetector, load_image, save_image

try:  # Tkinter is only needed for the desktop interface.
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import tkinter.font as tkfont
    from PIL import Image, ImageDraw, ImageTk
except ImportError as exc:  # pragma: no cover - depends on the Python install
    tk = None
    _TK_IMPORT_ERROR = exc

# Palette
BG = "#eef1f6"
SURFACE = "#ffffff"
BORDER = "#dde3ec"
TEXT = "#0f172a"
MUTED = "#64748b"
HEADER = "#0f172a"
HEADER_BTN = "#1e293b"
HEADER_BTN_HOVER = "#334155"
ACCENT = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
CANVAS_BG = "#1e2533"
CANVAS_TEXT = "#94a3b8"
VERDICTS = {  # kind: (background, foreground)
    "idle": ("#e2e8f0", "#334155"),
    "busy": ("#dbeafe", "#1e40af"),
    "alert": ("#fee2e2", "#b91c1c"),
    "clean": ("#dcfce7", "#15803d"),
    "error": ("#fef3c7", "#92400e"),
}
SENSITIVITY = {  # label: minimum number of consistent matches
    "Low (fewer false alarms)": 12,
    "Balanced (recommended)": 8,
    "High (smaller copies)": 5,
}
ORIGINAL_EMPTY = "Open an image to begin\n\nClick here or press Ctrl+O\nJPG · PNG · BMP · TIFF · WebP"
RESULT_EMPTY = "Results appear here after analysis"
IDLE_VERDICT = ("idle", "Not analyzed", "Open an image to check it for copied regions.")
FILETYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("All files", "*")]
DISPLAY_MAX = 2000  # longest side kept for on-screen previews


def _enable_windows_dpi_awareness() -> None:
    """Render crisply on high-DPI Windows displays instead of being bitmap-scaled."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # pragma: no cover - older Windows versions
        pass


def _to_preview(array) -> "Image.Image":
    image = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
    image.thumbnail((DISPLAY_MAX, DISPLAY_MAX), Image.Resampling.LANCZOS)
    return image


def _app_icon() -> "Image.Image":
    """Draw a small shield icon so the window does not use the default Tk feather."""
    size = 64
    icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    draw.polygon([(32, 4), (58, 14), (54, 40), (32, 60), (10, 40), (6, 14)], fill=ACCENT)
    draw.line([(20, 32), (29, 42), (45, 22)], fill="white", width=6, joint="curve")
    return icon


class ImagePanel:
    """A titled, resizable image view with an empty-state message."""

    def __init__(self, app: "ImageGuardApp", parent, title: str, empty_text: str) -> None:
        self.app = app
        self.empty_text = empty_text
        self.image: Image.Image | None = None
        self.full = None  # full-resolution BGR array for the zoom window
        self._photo = None
        self._pending = None
        self.badge: tuple[str, str, str] | None = None  # (text, background, foreground)
        self.frame = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        self.header = tk.Frame(self.frame, bg=SURFACE)
        self.header.pack(fill="x", padx=12, pady=(10, 8))
        tk.Label(self.header, text=title, bg=SURFACE, fg=TEXT, font=app.fonts["h2"]).pack(side="left")
        self.canvas = tk.Canvas(self.frame, bg=CANVAS_BG, highlightthickness=0, cursor="arrow")
        self.canvas.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        self.canvas.bind("<Configure>", lambda _e: self.schedule_redraw())
        self.canvas.bind("<Double-Button-1>", lambda _e: self.open_zoom())

    def add_footer(self) -> tk.Frame:
        footer = tk.Frame(self.frame, bg=SURFACE)
        footer.pack(side="bottom", fill="x", padx=12, pady=(6, 8), before=self.canvas)
        return footer

    def set_image(self, array, badge: tuple[str, str, str] | None = None) -> None:
        self.badge = badge
        self.full = array
        self.image = _to_preview(array) if array is not None else None
        self.canvas.configure(cursor="hand2" if self.image is not None else "arrow")
        self.redraw()

    def set_message(self, text: str) -> None:
        self.full = None
        self.image = None
        self.badge = None
        self.empty_text = text
        self.canvas.configure(cursor="arrow")
        self.redraw()

    def schedule_redraw(self) -> None:
        if self._pending is not None:
            self.canvas.after_cancel(self._pending)
        self._pending = self.canvas.after(60, self.redraw)

    def redraw(self) -> None:
        self._pending = None
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
        if self.image is None:
            canvas.create_text(width / 2, height / 2, text=self.empty_text, fill=CANVAS_TEXT,
                               font=self.app.fonts["body"], justify="center", width=max(width - 40, 50))
            return
        pad = 16
        scale = min((width - pad) / self.image.width, (height - pad) / self.image.height, 3.0)
        size = (max(int(self.image.width * scale), 1), max(int(self.image.height * scale), 1))
        self._photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.LANCZOS))
        canvas.create_image(width / 2, height / 2, image=self._photo, anchor="center")
        canvas.create_text(width - 10, height - 8, text="Double-click to enlarge", anchor="se",
                           fill=CANVAS_TEXT, font=self.app.fonts["small"])
        if self.badge:
            text, background, foreground = self.badge
            label = canvas.create_text(22, 20, text=text, anchor="nw", fill=foreground,
                                       font=self.app.fonts["metric"])
            x1, y1, x2, y2 = canvas.bbox(label)
            box = canvas.create_rectangle(x1 - 10, y1 - 5, x2 + 10, y2 + 5, fill=background, outline="")
            canvas.tag_lower(box, label)

    def open_zoom(self) -> None:
        if self.full is None:
            return
        top = tk.Toplevel(self.app)
        title = self.app.source_path.name if self.app.source_path else "Image"
        top.title(f"{title} — full size")
        top.configure(bg=CANVAS_BG)
        image = Image.fromarray(cv2.cvtColor(self.full, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(image)
        canvas = tk.Canvas(top, bg=CANVAS_BG, highlightthickness=0,
                           scrollregion=(0, 0, image.width, image.height))
        xbar = ttk.Scrollbar(top, orient="horizontal", command=canvas.xview)
        ybar = ttk.Scrollbar(top, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        top.rowconfigure(0, weight=1)
        top.columnconfigure(0, weight=1)
        canvas.create_image(0, 0, image=photo, anchor="nw")
        canvas.image = photo  # type: ignore[attr-defined]  # keep a reference
        # Drag to pan.
        canvas.bind("<ButtonPress-1>", lambda e: canvas.scan_mark(e.x, e.y))
        canvas.bind("<B1-Motion>", lambda e: canvas.scan_dragto(e.x, e.y, gain=1))
        canvas.configure(cursor="fleur")
        screen_w, screen_h = top.winfo_screenwidth(), top.winfo_screenheight()
        top.geometry(f"{min(image.width + 20, int(screen_w * 0.9))}x{min(image.height + 20, int(screen_h * 0.85))}")
        top.bind("<Escape>", lambda _e: top.destroy())
        # Release the large image on the Tk thread when the window closes.
        top.bind("<Destroy>", lambda e: setattr(canvas, "image", None) if e.widget is top else None)


class ImageGuardApp(tk.Tk if tk else object):  # type: ignore[misc]
    def __init__(self) -> None:
        _enable_windows_dpi_awareness()
        super().__init__()
        self.title("ImageGuard — Manipulated Image Detector")
        self.geometry("1240x760")
        self.minsize(960, 640)
        self.configure(bg=BG)
        self.source_path: Path | None = None
        self.image = None
        self.valid_mask = None
        self.result = None
        self._busy = False
        self._job = 0
        self._icon = ImageTk.PhotoImage(_app_icon())
        self.iconphoto(True, self._icon)
        self._init_fonts()
        self._init_styles()
        self._build()
        self._bind_shortcuts()
        self._set_verdict(*IDLE_VERDICT)

    # ----------------------------------------------------------------- setup
    def _init_fonts(self) -> None:
        family = tkfont.nametofont("TkDefaultFont").actual("family")
        self.fonts = {
            "title": tkfont.Font(family=family, size=16, weight="bold"),
            "subtitle": tkfont.Font(family=family, size=10),
            "h2": tkfont.Font(family=family, size=11, weight="bold"),
            "body": tkfont.Font(family=family, size=10),
            "small": tkfont.Font(family=family, size=9),
            "verdict": tkfont.Font(family=family, size=13, weight="bold"),
            "metric": tkfont.Font(family=family, size=10, weight="bold"),
        }

    def _init_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=self.fonts["body"], background=BG, foreground=TEXT)
        style.configure("Header.TButton", background=HEADER_BTN, foreground="white", borderwidth=0,
                        focusthickness=0, focuscolor=HEADER_BTN, padding=(14, 7))
        style.map("Header.TButton",
                  background=[("disabled", HEADER_BTN), ("pressed", ACCENT_HOVER), ("active", HEADER_BTN_HOVER)],
                  foreground=[("disabled", "#64748b")])
        style.configure("Accent.TButton", background=ACCENT, foreground="white", borderwidth=0,
                        focusthickness=0, focuscolor=ACCENT, padding=(16, 7))
        style.map("Accent.TButton",
                  background=[("disabled", "#334155"), ("pressed", "#1e40af"), ("active", ACCENT_HOVER)],
                  foreground=[("disabled", "#64748b")])
        style.configure("Card.TCombobox", padding=6, fieldbackground=SURFACE, background=SURFACE,
                        foreground=TEXT, bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE,
                        arrowcolor=MUTED, arrowsize=14)
        style.map("Card.TCombobox", fieldbackground=[("readonly", SURFACE)], background=[("readonly", SURFACE)],
                  bordercolor=[("focus", ACCENT)], selectbackground=[("readonly", SURFACE)],
                  selectforeground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", SURFACE)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.font", self.fonts["body"])
        style.configure("Confidence.Horizontal.TProgressbar", troughcolor="#e2e8f0", background=ACCENT,
                        bordercolor="#e2e8f0", lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
        style.configure("Status.Horizontal.TProgressbar", troughcolor=BORDER, background=ACCENT,
                        bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, thickness=6)
        style.configure("TScrollbar", background=HEADER_BTN, troughcolor=CANVAS_BG, borderwidth=0,
                        arrowcolor=CANVAS_TEXT)

    def _build(self) -> None:
        self._build_header()
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=16)
        self._build_sidebar(body)
        panels = tk.Frame(body, bg=BG)
        panels.pack(side="left", fill="both", expand=True)
        panels.columnconfigure((0, 1), weight=1, uniform="panels")
        panels.rowconfigure(0, weight=1)
        self.original = ImagePanel(self, panels, "Original", ORIGINAL_EMPTY)
        self.original.frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.image_info = tk.Label(self.original.add_footer(), text="No image loaded", bg=SURFACE, fg=MUTED,
                                   font=self.fonts["small"], anchor="w")
        self.image_info.pack(fill="x")
        self.original.canvas.bind("<Button-1>", lambda _e: self.open_image() if self.image is None else None)
        self.original.canvas.configure(cursor="hand2")
        self.marked = ImagePanel(self, panels, "Analysis", RESULT_EMPTY)
        self.marked.frame.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self._build_legend(self.marked.add_footer())
        self._build_statusbar()

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=HEADER)
        header.pack(fill="x")
        inner = tk.Frame(header, bg=HEADER)
        inner.pack(fill="x", padx=16, pady=12)
        tk.Label(inner, image=self._small_icon(), bg=HEADER).pack(side="left", padx=(0, 10))
        titles = tk.Frame(inner, bg=HEADER)
        titles.pack(side="left")
        tk.Label(titles, text="ImageGuard", bg=HEADER, fg="white", font=self.fonts["title"]).pack(anchor="w")
        tk.Label(titles, text="Copy-move manipulation screening", bg=HEADER, fg="#94a3b8",
                 font=self.fonts["subtitle"]).pack(anchor="w")
        actions = tk.Frame(inner, bg=HEADER)
        actions.pack(side="right")
        self.open_btn = ttk.Button(actions, text="Open image…", style="Header.TButton", command=self.open_image)
        self.open_btn.pack(side="left", padx=(0, 8))
        self.analyze_btn = ttk.Button(actions, text="Analyze", style="Accent.TButton",
                                      command=self.analyze, state="disabled")
        self.analyze_btn.pack(side="left", padx=(0, 8))
        self.save_btn = ttk.Button(actions, text="Save result…", style="Header.TButton",
                                   command=self.save, state="disabled")
        self.save_btn.pack(side="left", padx=(0, 8))
        self.clear_btn = ttk.Button(actions, text="Clear", style="Header.TButton",
                                    command=self.clear, state="disabled")
        self.clear_btn.pack(side="left")

    def _small_icon(self):
        self._header_icon = ImageTk.PhotoImage(_app_icon().resize((36, 36), Image.Resampling.LANCZOS))
        return self._header_icon

    def _card(self, parent, title: str) -> tk.Frame:
        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", pady=(0, 12))
        tk.Label(card, text=title.upper(), bg=SURFACE, fg=MUTED, font=self.fonts["small"]).pack(
            anchor="w", padx=14, pady=(12, 6))
        content = tk.Frame(card, bg=SURFACE)
        content.pack(fill="x", padx=14, pady=(0, 14))
        return content

    def _metric_row(self, parent, label: str) -> tk.StringVar:
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, bg=SURFACE, fg=MUTED, font=self.fonts["body"]).pack(side="left")
        var = tk.StringVar(value="—")
        tk.Label(row, textvariable=var, bg=SURFACE, fg=TEXT, font=self.fonts["metric"]).pack(side="right")
        return var

    def _build_sidebar(self, body) -> None:
        side = tk.Frame(body, bg=BG, width=300)
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)

        result = self._card(side, "Result")
        self.verdict_label = tk.Label(result, font=self.fonts["verdict"], anchor="w", justify="left",
                                      padx=12, pady=10, wraplength=240)
        self.verdict_label.pack(fill="x")
        self.verdict_detail = tk.Label(result, bg=SURFACE, fg=MUTED, font=self.fonts["body"], justify="left",
                                       anchor="w", wraplength=260)
        self.verdict_detail.pack(fill="x", pady=(8, 10))
        conf_row = tk.Frame(result, bg=SURFACE)
        conf_row.pack(fill="x")
        tk.Label(conf_row, text="Confidence", bg=SURFACE, fg=MUTED, font=self.fonts["body"]).pack(side="left")
        self.confidence_text = tk.StringVar(value="—")
        tk.Label(conf_row, textvariable=self.confidence_text, bg=SURFACE, fg=TEXT,
                 font=self.fonts["metric"]).pack(side="right")
        self.confidence_bar = ttk.Progressbar(result, style="Confidence.Horizontal.TProgressbar",
                                              maximum=100, value=0)
        self.confidence_bar.pack(fill="x", pady=(4, 10))
        self.regions_var = self._metric_row(result, "Copied regions")
        self.matches_var = self._metric_row(result, "Consistent matches")
        self.offset_var = self._metric_row(result, "Copy offset")
        self.edits_var = self._metric_row(result, "Copy edits")
        tk.Label(result, text="A screening aid, not proof. Repeated patterns can cause false alarms.",
                 bg=SURFACE, fg=MUTED, font=self.fonts["small"], justify="left", wraplength=260).pack(
            anchor="w", pady=(12, 0))

        settings = self._card(side, "Sensitivity")
        self.sensitivity = tk.StringVar(value="Balanced (recommended)")
        combo = ttk.Combobox(settings, textvariable=self.sensitivity, values=list(SENSITIVITY),
                             state="readonly", style="Card.TCombobox")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda _e: self.analyze() if self.image is not None else None)

    def _build_legend(self, parent) -> None:
        legend = tk.Frame(parent, bg=SURFACE)
        legend.pack(side="left")
        for color, text, filled in (("#e2504a", "Suspicious area", True), ("#facc15", "Region outline", False)):
            swatch = tk.Canvas(legend, width=12, height=12, bg=SURFACE, highlightthickness=0)
            if filled:
                swatch.create_rectangle(1, 1, 11, 11, fill=color, outline=color)
            else:
                swatch.create_rectangle(2, 2, 10, 10, outline=color, width=2)
            swatch.pack(side="left", padx=(0 if filled else 14, 5))
            tk.Label(legend, text=text, bg=SURFACE, fg=MUTED, font=self.fonts["small"]).pack(side="left")

    def _build_statusbar(self) -> None:
        bar = tk.Frame(self, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        bar.pack(side="bottom", fill="x", before=self.winfo_children()[1])
        self.status = tk.StringVar(value="Ready.")
        tk.Label(bar, textvariable=self.status, bg=SURFACE, fg=MUTED, font=self.fonts["small"],
                 anchor="w").pack(side="left", padx=12, pady=5)
        tk.Label(bar, text="Ctrl+O open  ·  Ctrl+Enter analyze  ·  Ctrl+S save  ·  Ctrl+W clear", bg=SURFACE,
                 fg=MUTED,
                 font=self.fonts["small"]).pack(side="right", padx=12)
        self.progress = ttk.Progressbar(bar, style="Status.Horizontal.TProgressbar", mode="indeterminate",
                                        length=160)

    def _bind_shortcuts(self) -> None:
        for sequence, handler in (("<Control-o>", self.open_image), ("<Control-O>", self.open_image),
                                  ("<Control-s>", self.save), ("<Control-S>", self.save),
                                  ("<Control-w>", self.clear), ("<Control-W>", self.clear),
                                  ("<Control-Return>", self.analyze), ("<F5>", self.analyze)):
            self.bind(sequence, lambda _e, h=handler: h())

    # ---------------------------------------------------------------- state
    def _set_verdict(self, kind: str, title: str, detail: str) -> None:
        background, foreground = VERDICTS[kind]
        self.verdict_label.configure(text=title, bg=background, fg=foreground)
        self.verdict_detail.configure(text=detail)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.progress.pack(side="right", padx=12)
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.pack_forget()
        self.open_btn.configure(state="normal")
        self.analyze_btn.configure(state="disabled" if busy or self.image is None else "normal")
        self.save_btn.configure(state="normal" if not busy and self.result is not None else "disabled")
        self.clear_btn.configure(state="normal" if self.image is not None else "disabled")

    def _reset_result_fields(self) -> None:
        self.confidence_bar.configure(value=0)
        self.confidence_text.set("—")
        for var in (self.regions_var, self.matches_var, self.offset_var, self.edits_var):
            var.set("—")

    # -------------------------------------------------------------- actions
    def open_image(self) -> None:
        selected = filedialog.askopenfilename(parent=self, filetypes=FILETYPES)
        if selected:
            self.load_path(selected)

    def load_path(self, path: str | Path) -> None:
        """Load an image file into the window and start analyzing it."""
        try:
            image, valid_mask = load_image(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("ImageGuard", str(exc), parent=self)
            return
        self.source_path = Path(path)
        self.image, self.valid_mask = image, valid_mask
        self.result = None
        self.original.set_image(image)
        self.marked.set_message(RESULT_EMPTY)
        height, width = image.shape[:2]
        details = f"{_shorten(self.source_path.name, 32)}  ·  {width} × {height} px"
        if valid_mask is not None:
            details += "  ·  transparency ignored"
        self.image_info.configure(text=details)
        self._reset_result_fields()
        self.analyze()

    def clear(self) -> None:
        """Remove the current image and its results and return to the start screen."""
        if self.image is None:
            return
        self._job += 1  # any analysis still running is discarded when it finishes
        for window in self.winfo_children():
            if isinstance(window, tk.Toplevel):  # full-size views of the old image
                window.destroy()
        self.source_path = None
        self.image = self.valid_mask = self.result = None
        self.original.set_message(ORIGINAL_EMPTY)
        self.original.canvas.configure(cursor="hand2")  # click to open again
        self.marked.set_message(RESULT_EMPTY)
        self.image_info.configure(text="No image loaded")
        self._reset_result_fields()
        self._set_verdict(*IDLE_VERDICT)
        self._set_busy(False)
        self.status.set("Cleared. Open an image to start again.")

    def analyze(self) -> None:
        if self.image is None:
            return
        self._job += 1
        job = self._job
        detector = CopyMoveDetector(min_matches=SENSITIVITY[self.sensitivity.get()])
        image, mask = self.image, self.valid_mask
        outcome: dict = {}

        def work() -> None:
            started = time.perf_counter()
            try:
                outcome["result"] = detector.analyze(image, mask)
            except Exception as exc:  # reported in the window, not lost in the thread
                outcome["error"] = exc
            outcome["seconds"] = time.perf_counter() - started

        # Tk objects must be freed on the Tk thread. Collect pending garbage now so
        # the garbage collector does not finalize them inside the worker thread.
        gc.collect()
        thread = threading.Thread(target=work, daemon=True)
        self.result = None
        self._reset_result_fields()
        self._set_verdict("busy", "Analyzing…", "Looking for regions that appear more than once.")
        self.marked.set_message("Analyzing…")
        self.status.set(f"Analyzing {self.source_path.name if self.source_path else 'image'}…")
        self._set_busy(True)
        thread.start()
        self.after(40, self._wait_for, thread, job, outcome)

    def _wait_for(self, thread: "threading.Thread", job: int, outcome: dict) -> None:
        if thread.is_alive():
            self.after(40, self._wait_for, thread, job, outcome)
            return
        if job != self._job:  # a newer analysis replaced this one
            return
        if "error" in outcome:
            self._set_busy(False)
            self._set_verdict("error", "Analysis failed", str(outcome["error"]))
            self.marked.set_message("Analysis failed")
            self.status.set("Analysis failed.")
            return
        result = outcome["result"]
        self.result = result
        self._set_busy(False)
        self.marked.set_image(result.annotated, badge=(
            ("Suspicious regions marked", VERDICTS["alert"][0], VERDICTS["alert"][1]) if result.manipulated
            else ("✓  No suspicious regions", VERDICTS["clean"][0], VERDICTS["clean"][1])))
        self.matches_var.set(str(result.match_count))
        self.regions_var.set(str(len(result.regions)))
        if result.manipulated:
            several = len(result.regions) > 1
            self._set_verdict("alert", "Possible manipulation",
                              "Several areas appear to be copied. Matching pairs share a number." if several
                              else "Part of this image appears to be copied elsewhere in it.")
            self.confidence_bar.configure(value=result.confidence)
            self.confidence_text.set(f"{result.confidence:.0f}%")
            self.offset_var.set(_describe_offset(result.shift))
            self.edits_var.set(describe_edits(result.regions[0]) if result.regions else "—")
        else:
            self._set_verdict("clean", "No manipulation detected", result.message)
        name = self.source_path.name if self.source_path else "image"
        self.status.set(f"Analysis of {name} completed in {outcome['seconds']:.1f} s.")

    def save(self) -> None:
        if self.result is None or self._busy:
            return
        initial = f"{self.source_path.stem}_marked.png" if self.source_path else "imageguard_result.png"
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".png", initialfile=initial,
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        try:
            saved = save_image(path, self.result.annotated)
        except OSError as exc:
            messagebox.showerror("ImageGuard", str(exc), parent=self)
            return
        self.status.set(f"Saved marked image to {saved}")


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_edits(region) -> str:
    """Summarize how a copy differs from its source, e.g. 'Mirrored, rotated 15°'."""
    parts = []
    if region.mirrored:
        parts.append("mirrored")
    if abs(region.rotation) >= 2:
        parts.append(f"rotated {abs(region.rotation):.0f}°")
    if abs(region.scale - 1.0) >= 0.05:
        parts.append(f"scaled {region.scale:.2f}×")
    return ", ".join(parts).capitalize() if parts else "Moved only"


def _describe_offset(shift) -> str:
    if shift is None:
        return "—"
    dx, dy = int(shift[0]), int(shift[1])
    parts = []
    if dx:
        parts.append(f"{'→' if dx > 0 else '←'} {abs(dx)}")
    if dy:
        parts.append(f"{'↓' if dy > 0 else '↑'} {abs(dy)}")
    return "  ".join(parts) + " px" if parts else "0 px"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect copied and repositioned regions in an image.")
    parser.add_argument("input", nargs="?", help="Input image; omit to open the desktop application")
    parser.add_argument("-o", "--output", default="imageguard_result.png", help="Output image path")
    args = parser.parse_args()
    if args.input:
        try:
            image, valid_mask = load_image(args.input)
            result = CopyMoveDetector().analyze(image, valid_mask)
            saved = save_image(args.output, result.annotated)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print(result.message)
        print(f"Manipulation suspected: {'yes' if result.manipulated else 'no'}")
        print(f"Confidence: {result.confidence:.0f}%")
        for number, region in enumerate(result.regions, start=1):
            x, y, w, h = region.source_box
            cx, cy, cw, ch = region.copy_box
            print(f"Region {number}: area at ({x}, {y}) size {w}×{h} matches area at ({cx}, {cy}) size {cw}×{ch}; "
                  f"{describe_edits(region).lower()}; {region.matches} matches")
        print(f"Marked image: {saved}")
        return

    if tk is None:
        print(f"Error: the desktop interface needs Tkinter, which is not available ({_TK_IMPORT_ERROR}).\n"
              "On Ubuntu/Debian/WSL install it with: sudo apt install python3-tk\n"
              "You can still use the command line: python app.py IMAGE --output result.png",
              file=sys.stderr)
        sys.exit(1)
    try:
        app = ImageGuardApp()
    except tk.TclError as exc:
        print(f"Error: could not open a window ({exc}).\n"
              "No graphical display is available. On WSL use Windows 11 (WSLg) or run the\n"
              "command-line mode: python app.py IMAGE --output result.png", file=sys.stderr)
        sys.exit(1)
    app.mainloop()


if __name__ == "__main__":
    main()
