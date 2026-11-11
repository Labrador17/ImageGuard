"""Desktop and command-line entry point for ImageGuard."""

from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from detector import CopyMoveDetector, analyze_file


class ImageGuardApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ImageGuard — Manipulated Image Detector")
        self.geometry("1100x720")
        self.minsize(850, 600)
        self.detector = CopyMoveDetector()
        self.source_path: Path | None = None
        self.result = None
        self._photos: list[ImageTk.PhotoImage] = []
        self._build()

    def _build(self) -> None:
        header = ttk.Frame(self, padding=16)
        header.pack(fill="x")
        ttk.Label(header, text="ImageGuard", font=("Arial", 24, "bold")).pack(side="left")
        ttk.Label(header, text="Copy-move manipulation screening", font=("Arial", 12)).pack(side="left", padx=14)
        controls = ttk.Frame(self, padding=(16, 0, 16, 12))
        controls.pack(fill="x")
        ttk.Button(controls, text="Open Image", command=self.open_image).pack(side="left")
        self.analyze_btn = ttk.Button(controls, text="Analyze", command=self.analyze, state="disabled")
        self.analyze_btn.pack(side="left", padx=8)
        self.save_btn = ttk.Button(controls, text="Save Marked Image", command=self.save, state="disabled")
        self.save_btn.pack(side="left")
        self.status = tk.StringVar(value="Select a JPG or PNG image to begin.")
        ttk.Label(self, textvariable=self.status, padding=(16, 0, 16, 12)).pack(fill="x")
        images = ttk.Frame(self, padding=12)
        images.pack(fill="both", expand=True)
        self.original = self._panel(images, "Original image")
        self.original.pack(side="left", fill="both", expand=True, padx=4)
        self.marked = self._panel(images, "Analysis result")
        self.marked.pack(side="left", fill="both", expand=True, padx=4)
        self.summary = tk.StringVar(value="No analysis completed.")
        ttk.Label(self, textvariable=self.summary, padding=16, font=("Arial", 11, "bold"), wraplength=1000).pack(fill="x")

    @staticmethod
    def _panel(parent: ttk.Frame, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        label = ttk.Label(frame, anchor="center")
        label.pack(fill="both", expand=True)
        frame.image_label = label  # type: ignore[attr-defined]
        return frame

    def _show(self, array, panel: ttk.LabelFrame) -> None:
        rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((500, 480), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        panel.image_label.configure(image=photo)  # type: ignore[attr-defined]
        self._photos.append(photo)
        self._photos = self._photos[-2:]

    def open_image(self) -> None:
        selected = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not selected:
            return
        image = cv2.imread(selected)
        if image is None:
            messagebox.showerror("ImageGuard", "That file could not be read as an image.")
            return
        self.source_path = Path(selected)
        self._show(image, self.original)
        self.analyze_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        self.status.set(f"Ready to analyze: {self.source_path.name}")
        self.summary.set("No analysis completed.")

    def analyze(self) -> None:
        if not self.source_path:
            return
        image = cv2.imread(str(self.source_path))
        try:
            self.result = self.detector.analyze(image)
        except ValueError as exc:
            messagebox.showerror("ImageGuard", str(exc))
            return
        self._show(self.result.annotated, self.marked)
        verdict = "POSSIBLE MANIPULATION" if self.result.manipulated else "NO MANIPULATION DETECTED"
        confidence = f" Confidence: {self.result.confidence:.0f}%." if self.result.manipulated else ""
        self.summary.set(f"{verdict}.{confidence} {self.result.message}")
        self.status.set("Analysis complete. Results are a screening aid, not proof of authenticity.")
        self.save_btn.configure(state="normal")

    def save(self) -> None:
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path and cv2.imwrite(path, self.result.annotated):
            messagebox.showinfo("ImageGuard", f"Marked image saved to:\n{path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect copied and repositioned regions in an image.")
    parser.add_argument("input", nargs="?", help="Input image; omit to open the desktop application")
    parser.add_argument("-o", "--output", default="imageguard_result.png", help="Output image path")
    args = parser.parse_args()
    if args.input:
        result = analyze_file(args.input, args.output)
        print(result.message)
        print(f"Manipulation suspected: {'yes' if result.manipulated else 'no'}")
        print(f"Confidence: {result.confidence:.0f}%")
        print(f"Marked image: {args.output}")
    else:
        ImageGuardApp().mainloop()


if __name__ == "__main__":
    main()
