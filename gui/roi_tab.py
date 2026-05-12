import customtkinter as ctk
from tkinter import messagebox, Canvas
from PIL import Image, ImageTk
import numpy as np

from Core.noise import inject_gaussian_noise, inject_uniform_noise
from Core.roi_stats import compute_roi_statistics
from Core.histogram import compute_histogram


class ROITab(ctk.CTkFrame):
    """
    ROI Statistical Analysis & Noise Injection tab for Phase 2.
    Allows the user to inject synthetic noise, draw a rectangular ROI
    on the image, and view local histogram, mean, and variance.
    """

    def __init__(self, parent, workbench):
        super().__init__(parent, fg_color="transparent")
        self.workbench = workbench
        self._photo_ref = None
        self._roi_start = None
        self._roi_end = None
        self._roi_rect_id = None
        self._display_arr = None

        self._construct_ui()

    def _construct_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)

        left_panel = ctk.CTkFrame(self, width=220, corner_radius=8)
        left_panel.grid(row=0, column=0, sticky="ns", padx=5, pady=5)
        left_panel.grid_propagate(False)

        ctk.CTkLabel(left_panel, text="Noise Injection",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(padx=10, pady=(10, 8))

        ctk.CTkLabel(left_panel, text="Noise Type:").pack(padx=10, pady=(5, 2), anchor="w")
        self.noise_type_var = ctk.StringVar(value="Gaussian")
        self.noise_type_menu = ctk.CTkOptionMenu(
            left_panel, values=["Gaussian", "Uniform"],
            variable=self.noise_type_var, width=180,
            command=self._on_noise_type_change)
        self.noise_type_menu.pack(padx=10, pady=2)

        self.param1_label = ctk.CTkLabel(left_panel, text="Mean:")
        self.param1_label.pack(padx=10, pady=(8, 2), anchor="w")
        self.param1_entry = ctk.CTkEntry(left_panel, placeholder_text="0", width=180)
        self.param1_entry.pack(padx=10, pady=2)
        self.param1_entry.insert(0, "0")

        self.param2_label = ctk.CTkLabel(left_panel, text="Std Dev:")
        self.param2_label.pack(padx=10, pady=(5, 2), anchor="w")
        self.param2_entry = ctk.CTkEntry(left_panel, placeholder_text="25", width=180)
        self.param2_entry.pack(padx=10, pady=2)
        self.param2_entry.insert(0, "25")

        self.btn_inject = ctk.CTkButton(
            left_panel, text="Inject Noise", command=self._on_inject_noise,
            width=180, height=34, font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_inject.pack(padx=10, pady=(15, 10))

        sep = ctk.CTkLabel(left_panel, text="─" * 25, text_color="#444444")
        sep.pack(padx=5, pady=5)

        ctk.CTkLabel(left_panel, text="ROI Analysis",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(padx=10, pady=(5, 5))

        hint = ctk.CTkLabel(left_panel, text="Click & drag on the\nimage to draw ROI",
                            font=ctk.CTkFont(size=11), text_color="#888888")
        hint.pack(padx=10, pady=(2, 5))

        self.btn_compute_roi = ctk.CTkButton(
            left_panel, text="Compute ROI Stats", command=self._on_compute_roi,
            width=180, height=34)
        self.btn_compute_roi.pack(padx=10, pady=5)

        canvas_frame = ctk.CTkFrame(self, corner_radius=8)
        canvas_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        self._canvas = Canvas(canvas_frame, bg="#1a1a2e", highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self._canvas.bind("<ButtonPress-1>", self._on_mouse_press)
        self._canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_release)

        right_panel = ctk.CTkFrame(self, width=230, corner_radius=8)
        right_panel.grid(row=0, column=2, sticky="ns", padx=5, pady=5)
        right_panel.grid_propagate(False)

        ctk.CTkLabel(right_panel, text="ROI Statistics",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(padx=10, pady=(10, 8))

        self._hist_canvas = Canvas(right_panel, width=200, height=140, bg="#1a1a2e",
                                   highlightthickness=0)
        self._hist_canvas.pack(padx=10, pady=5)

        self.stats_text = ctk.CTkTextbox(right_panel, width=200, height=120,
                                         state="disabled", font=ctk.CTkFont(size=12))
        self.stats_text.pack(fill="x", padx=10, pady=5)

    def _on_noise_type_change(self, _val):
        ntype = self.noise_type_var.get()
        if ntype == "Gaussian":
            self.param1_label.configure(text="Mean:")
            self.param2_label.configure(text="Std Dev:")
        else:
            self.param1_label.configure(text="Low:")
            self.param2_label.configure(text="High:")

    def _on_inject_noise(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        try:
            p1 = float(self.param1_entry.get().strip())
            p2 = float(self.param2_entry.get().strip())
        except ValueError:
            messagebox.showerror("Input Error", "Parameters must be valid numbers.")
            return

        ntype = self.noise_type_var.get()
        if ntype == "Gaussian":
            noisy = inject_gaussian_noise(source, mean_val=p1, std_dev=p2)
            desc = f"Gaussian Noise (μ={p1}, σ={p2})"
        else:
            noisy = inject_uniform_noise(source, low=p1, high=p2)
            desc = f"Uniform Noise [{p1}, {p2}]"

        self.workbench.pipeline.push(noisy, desc)
        self.workbench.refresh_all_displays()

    def _on_mouse_press(self, event):
        cx = int(self._canvas.canvasx(event.x))
        cy = int(self._canvas.canvasy(event.y))
        self._roi_start = (cx, cy)
        self._roi_end = (cx, cy)

        if self._roi_rect_id is not None:
            self._canvas.delete(self._roi_rect_id)
        self._roi_rect_id = self._canvas.create_rectangle(
            cx, cy, cx, cy, outline="yellow", width=2, dash=(4, 4))

    def _on_mouse_drag(self, event):
        if self._roi_start is None:
            return
        cx = int(self._canvas.canvasx(event.x))
        cy = int(self._canvas.canvasy(event.y))
        self._roi_end = (cx, cy)

        if self._roi_rect_id is not None:
            self._canvas.coords(self._roi_rect_id,
                                self._roi_start[0], self._roi_start[1], cx, cy)

    def _on_mouse_release(self, event):
        cx = int(self._canvas.canvasx(event.x))
        cy = int(self._canvas.canvasy(event.y))
        self._roi_end = (cx, cy)

    def _on_compute_roi(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        if self._roi_start is None or self._roi_end is None:
            messagebox.showwarning("No ROI", "Draw a rectangle on the image first.")
            return

        x1, y1 = self._roi_start
        x2, y2 = self._roi_end

        stats = compute_roi_statistics(source, x1, y1, x2, y2)

        if stats['pixel_count'] == 0:
            messagebox.showwarning("Empty ROI", "The selected region is empty.")
            return

        self._draw_roi_histogram(stats['histogram'])

        self.stats_text.configure(state="normal")
        self.stats_text.delete("1.0", "end")
        self.stats_text.insert("end", f"Pixels: {stats['pixel_count']}\n")
        self.stats_text.insert("end", f"Mean: {stats['mean']}\n")
        self.stats_text.insert("end", f"Variance: {stats['variance']}\n")
        self.stats_text.insert("end", f"Min: {stats['min_val']}\n")
        self.stats_text.insert("end", f"Max: {stats['max_val']}\n")
        self.stats_text.configure(state="disabled")

    def _draw_roi_histogram(self, hist):
        self._hist_canvas.delete("all")
        peak = max(hist.max(), 1)
        bw = 200.0 / 256
        for i in range(256):
            bh = int((hist[i] / peak) * 130)
            x0, x1 = i * bw, (i + 1) * bw
            c = f"#{i:02x}{i:02x}{i:02x}"
            self._hist_canvas.create_rectangle(x0, 140, x1, 140 - bh, fill=c, outline="")

    def show_image(self, pixel_array):
        self._display_arr = pixel_array
        pil_img = Image.fromarray(pixel_array.astype(np.uint8), mode='L')
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._roi_rect_id = None
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        self._canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
