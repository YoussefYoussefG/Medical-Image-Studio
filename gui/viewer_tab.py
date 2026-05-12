import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os

from Core.image_io import load_image, extract_metadata, save_processed_image
from Core.interpolation import zoom_image


class ViewerTab(ctk.CTkFrame):
    """
    Primary Multi-Format Viewport matching Phase 1 Section 1 explicit rules.
    Coordinates standard/DICOM loading, Metadata extraction table, and
    natively interpolated interactive interactive canvas zooming mapping.
    """
    def __init__(self, parent, workbench):
        super().__init__(parent, fg_color="transparent")
        self.workbench = workbench
        self._photo_ref = None
        self._zoom_factor = 1.0
        self._zoom_pending = None

        self._construct_ui()

    def _construct_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

        toolbar = ctk.CTkFrame(self, corner_radius=8)
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=5, pady=(5, 2))

        self.btn_load = ctk.CTkButton(toolbar, text="Load Image", command=self._on_load, width=120)
        self.btn_load.pack(side="left", padx=5, pady=5)

        self.btn_save = ctk.CTkButton(toolbar, text="Save Image", command=self._on_save, width=120)
        self.btn_save.pack(side="left", padx=5, pady=5)

        zoom_label = ctk.CTkLabel(toolbar, text="Zoom:")
        zoom_label.pack(side="left", padx=(20, 5), pady=5)

        self.zoom_slider = ctk.CTkSlider(toolbar, from_=0.25, to=3.0, number_of_steps=11,
                                         command=self._on_zoom_change, width=160)
        self.zoom_slider.set(1.0)
        self.zoom_slider.pack(side="left", padx=5, pady=5)

        self.zoom_value_lbl = ctk.CTkLabel(toolbar, text="1.00x", width=50)
        self.zoom_value_lbl.pack(side="left", padx=2, pady=5)

        interp_label = ctk.CTkLabel(toolbar, text="Interpolation:")
        interp_label.pack(side="left", padx=(15, 5), pady=5)

        self.interp_var = ctk.StringVar(value="nearest")
        self.interp_menu = ctk.CTkOptionMenu(toolbar, values=["nearest", "bilinear"],
                                             variable=self.interp_var, width=120,
                                             command=self._on_interp_change)
        self.interp_menu.pack(side="left", padx=5, pady=5)

        canvas_frame = ctk.CTkFrame(self, corner_radius=8)
        canvas_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        from tkinter import Canvas, Scrollbar
        self._canvas = Canvas(canvas_frame, bg="#1a1a2e", highlightthickness=0)
        scroll_v = Scrollbar(canvas_frame, orient="vertical", command=self._canvas.yview)
        scroll_h = Scrollbar(canvas_frame, orient="horizontal", command=self._canvas.xview)
        self._canvas.configure(yscrollcommand=scroll_v.set, xscrollcommand=scroll_h.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scroll_v.grid(row=0, column=1, sticky="ns")
        scroll_h.grid(row=1, column=0, sticky="ew")

        meta_frame = ctk.CTkFrame(self, width=220, corner_radius=8)
        meta_frame.grid(row=1, column=1, sticky="ns", padx=5, pady=5)
        meta_frame.grid_propagate(False)

        meta_title = ctk.CTkLabel(meta_frame, text="Image Metadata",
                                  font=ctk.CTkFont(size=14, weight="bold"))
        meta_title.pack(padx=10, pady=(10, 5))

        self.meta_text = ctk.CTkTextbox(meta_frame, width=200, state="disabled",
                                        font=ctk.CTkFont(size=12))
        self.meta_text.pack(fill="both", expand=True, padx=5, pady=5)

    def _on_load(self):
        filetypes = [
            ("All Supported", "*.dcm *.dicom *.jpg *.jpeg *.bmp *.png *.tif *.tiff"),
            ("DICOM", "*.dcm *.dicom"),
            ("JPEG", "*.jpg *.jpeg"),
            ("BMP", "*.bmp"),
            ("All Files", "*.*"),
        ]
        chosen = filedialog.askopenfilename(title="Select Medical Image", filetypes=filetypes)
        if not chosen:
            return

        try:
            pixel_data = load_image(chosen)
            meta = extract_metadata(chosen)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Failed to open image:\n{exc}")
            return

        self.workbench._loaded_filepath = chosen
        self.workbench.pipeline.reset()  # <--- CRITICAL FIX: Clear old history so standard filters apply strictly to the new image
        self.workbench.pipeline.set_original(pixel_data)

        self._display_metadata(meta)
        self.zoom_slider.set(1.0)
        self._zoom_factor = 1.0
        self.zoom_value_lbl.configure(text="1.00x")

        self.workbench.refresh_all_displays()

    def _display_metadata(self, meta_dict):
        self.meta_text.configure(state="normal")
        self.meta_text.delete("1.0", "end")
        for key, val in meta_dict.items():
            self.meta_text.insert("end", f"{key}: {val}\n")
        self.meta_text.configure(state="disabled")

    def _on_save(self):
        current = self.workbench.get_active_image()
        if current is None:
            messagebox.showwarning("No Image", "Load an image before saving.")
            return

        dest = filedialog.asksaveasfilename(
            title="Save Processed Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
        )
        if not dest:
            return

        try:
            save_processed_image(current, dest)
            messagebox.showinfo("Saved", f"Image saved to:\n{dest}")
        except Exception as exc:
            messagebox.showerror("Save Error", f"Could not save image:\n{exc}")

    def _on_zoom_change(self, value):
        self._zoom_factor = float(value)
        self.zoom_value_lbl.configure(text=f"{self._zoom_factor:.2f}x")
        if self._zoom_pending is not None:
            self.after_cancel(self._zoom_pending)
        self._zoom_pending = self.after(300, self._render_zoomed)

    def _on_interp_change(self, _choice):
        self._render_zoomed()

    def _render_zoomed(self):
        base = self.workbench.get_active_image()
        if base is None:
            return
        try:
            method = self.interp_var.get()
            zoomed = zoom_image(base, self._zoom_factor, method=method)
            self._put_on_canvas(zoomed)
        except Exception as exc:
            messagebox.showerror("Zoom Error", str(exc))

    def show_image(self, pixel_array):
        if abs(self._zoom_factor - 1.0) > 0.01:
            method = self.interp_var.get()
            try:
                display_arr = zoom_image(pixel_array, self._zoom_factor, method=method)
            except Exception:
                display_arr = pixel_array
        else:
            display_arr = pixel_array
        self._put_on_canvas(display_arr)

    def _put_on_canvas(self, arr):
        pil_img = Image.fromarray(arr.astype(np.uint8), mode='L')
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        self._canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
