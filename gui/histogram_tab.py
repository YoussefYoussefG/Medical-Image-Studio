import customtkinter as ctk
from tkinter import messagebox
from PIL import Image, ImageTk
import numpy as np

from Core.histogram import local_histogram_equalization, compute_histogram


class HistogramTab(ctk.CTkFrame):
    """
    GUI Component to facilitate Advanced Histogram Processing.
    Allows user to select block sizes directly mapped to our vectorized native equalizer.
    """
    def __init__(self, parent, workbench):
        super().__init__(parent, fg_color="transparent")
        self.workbench = workbench
        self._photo_ref = None

        self._construct_ui()

    def _construct_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)

        controls = ctk.CTkFrame(self, width=240, corner_radius=8)
        controls.grid(row=0, column=0, sticky="ns", padx=5, pady=5)
        controls.grid_propagate(False)

        title = ctk.CTkLabel(controls, text="Local Histogram\nEqualization",
                             font=ctk.CTkFont(size=14, weight="bold"))
        title.pack(padx=10, pady=(12, 8))

        blk_label = ctk.CTkLabel(controls, text="Block Size:")
        blk_label.pack(padx=10, pady=(10, 2), anchor="w")
        self.block_var = ctk.StringVar(value="8")
        self.block_menu = ctk.CTkOptionMenu(controls, values=["4", "8", "16", "32", "64"],
                                            variable=self.block_var, width=180)
        self.block_menu.pack(padx=10, pady=5)

        self.btn_equalize = ctk.CTkButton(controls, text="Apply Equalization",
                                          command=self._on_equalize, width=180, height=36,
                                          font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_equalize.pack(padx=10, pady=(15, 5))

        from tkinter import Canvas
        self._hist_canvas = Canvas(controls, width=200, height=150, bg="#1a1a2e", highlightthickness=0)
        self._hist_canvas.pack(padx=10, pady=(15, 5))

        self._canvas = Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self._canvas.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

    def _on_equalize(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Please load an image first.")
            return
        try:
            blk = int(self.block_var.get())
            if blk < 2:
                raise ValueError("too small")
        except ValueError:
            messagebox.showerror("Input Error", "Block size must be an integer >= 2.")
            return
        try:
            equalized = local_histogram_equalization(source, block_size=blk)
            self.workbench.pipeline.push(equalized, f"Local Hist. Eq. (block={blk})")
            self.workbench.refresh_all_displays()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _draw_histogram(self, img_array):
        hist = compute_histogram(img_array)
        self._hist_canvas.delete("all")
        peak = max(hist.max(), 1)
        bw = 200.0 / 256
        for i in range(256):
            bh = int((hist[i] / peak) * 140)
            x0, x1 = i * bw, (i + 1) * bw
            c = f"#{i:02x}{i:02x}{i:02x}"
            self._hist_canvas.create_rectangle(x0, 150, x1, 150 - bh, fill=c, outline="")

    def show_image(self, pixel_array):
        self._draw_histogram(pixel_array) # Extract mathematical histogram from original 1x scale
        
        # We fetch the zoom scale and interpolation mode from the main ViewerTab
        try:
            zoom_factor = self.workbench.viewer_tab._zoom_factor
            method = self.workbench.viewer_tab.interp_var.get()
        except AttributeError:
            zoom_factor = 1.0
            method = "nearest"

        if abs(zoom_factor - 1.0) > 0.01:
            from Core.interpolation import zoom_image
            try:
                display_arr = zoom_image(pixel_array, zoom_factor, method=method)
            except Exception:
                display_arr = pixel_array
        else:
            display_arr = pixel_array

        pil_img = Image.fromarray(display_arr.astype(np.uint8), mode='L')
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        self._canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
