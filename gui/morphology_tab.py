import customtkinter as ctk
from tkinter import messagebox, Canvas
from PIL import Image, ImageTk
import numpy as np

from Core.morphology import (
    threshold_image,
    build_structuring_element,
    erode,
    dilate,
    opening,
    closing,
)


class MorphologyTab(ctk.CTkFrame):
    """
    Clinical Morphological Engine tab (Bonus).
    Provides global thresholding to binarize the image, configurable
    Structuring Elements (Square/Cross), and the four core morphological
    operations: Erosion, Dilation, Opening, and Closing.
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

        ctk.CTkLabel(controls, text="Morphological\nEngine",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(padx=10, pady=(10, 8))

        sep1 = ctk.CTkLabel(controls, text="── Binarization ──", text_color="#555555",
                            font=ctk.CTkFont(size=11))
        sep1.pack(padx=5, pady=(5, 2))

        ctk.CTkLabel(controls, text="Threshold (0-255):").pack(padx=10, pady=(5, 2), anchor="w")

        self.thresh_slider = ctk.CTkSlider(controls, from_=0, to=255,
                                           number_of_steps=255, width=200,
                                           command=self._on_thresh_slide)
        self.thresh_slider.set(128)
        self.thresh_slider.pack(padx=10, pady=2)

        self.thresh_value_label = ctk.CTkLabel(controls, text="128",
                                               font=ctk.CTkFont(size=12))
        self.thresh_value_label.pack(padx=10, pady=2)

        self.btn_binarize = ctk.CTkButton(
            controls, text="Binarize Image", command=self._on_binarize,
            width=200, height=34, font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_binarize.pack(padx=10, pady=(5, 10))

        sep2 = ctk.CTkLabel(controls, text="── Structuring Element ──", text_color="#555555",
                            font=ctk.CTkFont(size=11))
        sep2.pack(padx=5, pady=(5, 2))

        ctk.CTkLabel(controls, text="SE Size:").pack(padx=10, pady=(5, 2), anchor="w")
        self.se_size_var = ctk.StringVar(value="3")
        self.se_size_menu = ctk.CTkOptionMenu(
            controls, values=["3", "5", "7"], variable=self.se_size_var, width=200)
        self.se_size_menu.pack(padx=10, pady=2)

        ctk.CTkLabel(controls, text="SE Shape:").pack(padx=10, pady=(5, 2), anchor="w")
        self.se_shape_var = ctk.StringVar(value="square")
        self.se_shape_menu = ctk.CTkOptionMenu(
            controls, values=["square", "cross"], variable=self.se_shape_var, width=200)
        self.se_shape_menu.pack(padx=10, pady=2)

        sep3 = ctk.CTkLabel(controls, text="── Operations ──", text_color="#555555",
                            font=ctk.CTkFont(size=11))
        sep3.pack(padx=5, pady=(10, 5))

        self.btn_erode = ctk.CTkButton(
            controls, text="Erode", command=lambda: self._apply_morph("erode"),
            width=200, height=32)
        self.btn_erode.pack(padx=10, pady=3)

        self.btn_dilate = ctk.CTkButton(
            controls, text="Dilate", command=lambda: self._apply_morph("dilate"),
            width=200, height=32)
        self.btn_dilate.pack(padx=10, pady=3)

        self.btn_open = ctk.CTkButton(
            controls, text="Opening", command=lambda: self._apply_morph("opening"),
            width=200, height=32, fg_color="#2d6a4f", hover_color="#1b4332")
        self.btn_open.pack(padx=10, pady=3)

        self.btn_close = ctk.CTkButton(
            controls, text="Closing", command=lambda: self._apply_morph("closing"),
            width=200, height=32, fg_color="#7b2d8b", hover_color="#5a1d6a")
        self.btn_close.pack(padx=10, pady=3)

        self._canvas = Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self._canvas.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

    def _on_thresh_slide(self, value):
        self.thresh_value_label.configure(text=str(int(value)))

    def _on_binarize(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        thresh = int(self.thresh_slider.get())
        binary = threshold_image(source, thresh)

        self.workbench.pipeline.push(binary, f"Threshold ({thresh})")
        self.workbench.refresh_all_displays()

    def _apply_morph(self, operation):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        unique_vals = np.unique(source)
        is_binary = len(unique_vals) <= 2 and all(v in (0, 255) for v in unique_vals)
        if not is_binary:
            messagebox.showwarning(
                "Not Binary",
                "The image must be binarized first.\n"
                "Use the 'Binarize Image' button above.")
            return

        se_size = int(self.se_size_var.get())
        se_shape = self.se_shape_var.get()
        se = build_structuring_element(se_size, se_shape)

        if operation == "erode":
            result = erode(source, se)
            desc = f"Erode {se_size}x{se_size} {se_shape}"
        elif operation == "dilate":
            result = dilate(source, se)
            desc = f"Dilate {se_size}x{se_size} {se_shape}"
        elif operation == "opening":
            result = opening(source, se)
            desc = f"Opening {se_size}x{se_size} {se_shape}"
        elif operation == "closing":
            result = closing(source, se)
            desc = f"Closing {se_size}x{se_size} {se_shape}"
        else:
            return

        self.workbench.pipeline.push(result, desc)
        self.workbench.refresh_all_displays()

    def show_image(self, pixel_array):
        pil_img = Image.fromarray(pixel_array.astype(np.uint8), mode='L')
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        self._canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
