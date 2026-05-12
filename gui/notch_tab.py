import customtkinter as ctk
from tkinter import messagebox, Canvas
from PIL import Image, ImageTk
import numpy as np

from Core.frequency import (
    compute_spectrum,
    spectrum_to_display,
    build_notch_reject_mask,
    apply_notch_filter,
)


class NotchTab(ctk.CTkFrame):
    """
    Interactive Notch Filtering tab for Phase 2.
    Displays the FFT magnitude spectrum, lets the user click on noise spikes,
    and applies Ideal/Butterworth/Gaussian notch reject filters with
    automatic conjugate symmetry.
    """

    def __init__(self, parent, workbench):
        super().__init__(parent, fg_color="transparent")
        self.workbench = workbench
        self._spectrum = None
        self._spectrum_display = None
        self._clicked_points = []
        self._spec_photo = None
        self._result_photo = None

        self._construct_ui()

    def _construct_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=1)

        controls = ctk.CTkFrame(self, width=220, corner_radius=8)
        controls.grid(row=0, column=0, sticky="ns", padx=5, pady=5)
        controls.grid_propagate(False)

        title = ctk.CTkLabel(controls, text="Notch Filtering",
                             font=ctk.CTkFont(size=14, weight="bold"))
        title.pack(padx=10, pady=(10, 8))

        ctk.CTkLabel(controls, text="Filter Shape:").pack(padx=10, pady=(8, 2), anchor="w")
        self.filter_type_var = ctk.StringVar(value="ideal")
        self.filter_type_menu = ctk.CTkOptionMenu(
            controls, values=["ideal", "butterworth", "gaussian"],
            variable=self.filter_type_var, width=180)
        self.filter_type_menu.pack(padx=10, pady=2)

        ctk.CTkLabel(controls, text="Notch Radius:").pack(padx=10, pady=(8, 2), anchor="w")
        self.radius_var = ctk.StringVar(value="10")
        self.radius_entry = ctk.CTkEntry(controls, textvariable=self.radius_var, width=180)
        self.radius_entry.pack(padx=10, pady=2)

        ctk.CTkLabel(controls, text="BW Order (Butterworth):").pack(padx=10, pady=(8, 2), anchor="w")
        self.order_var = ctk.StringVar(value="2")
        self.order_entry = ctk.CTkEntry(controls, textvariable=self.order_var, width=180)
        self.order_entry.pack(padx=10, pady=2)

        self.btn_compute_fft = ctk.CTkButton(
            controls, text="Show Spectrum", command=self._on_compute_fft,
            width=180, height=34, font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_compute_fft.pack(padx=10, pady=(15, 5))

        self.btn_apply = ctk.CTkButton(
            controls, text="Apply Notch Filter", command=self._on_apply_filter,
            width=180, height=34, font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_apply.pack(padx=10, pady=5)

        self.btn_clear = ctk.CTkButton(
            controls, text="Clear Points", command=self._on_clear_points,
            width=180, height=30, fg_color="#b05050", hover_color="#904040")
        self.btn_clear.pack(padx=10, pady=5)

        self.points_label = ctk.CTkLabel(controls, text="Clicked: 0 points",
                                         font=ctk.CTkFont(size=11))
        self.points_label.pack(padx=10, pady=(10, 5))

        hint = ctk.CTkLabel(controls, text="Click on bright\nspots in spectrum\nto place notches",
                            font=ctk.CTkFont(size=11), text_color="#888888")
        hint.pack(padx=10, pady=(5, 10))

        spec_frame = ctk.CTkFrame(self, corner_radius=8)
        spec_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        spec_frame.grid_rowconfigure(1, weight=1)
        spec_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(spec_frame, text="Magnitude Spectrum (click to mark noise)",
                     font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, padx=5, pady=(5, 2))

        self._spec_canvas = Canvas(spec_frame, bg="#1a1a2e", highlightthickness=0)
        self._spec_canvas.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self._spec_canvas.bind("<Button-1>", self._on_spectrum_click)

        result_frame = ctk.CTkFrame(self, corner_radius=8)
        result_frame.grid(row=0, column=2, sticky="nsew", padx=5, pady=5)
        result_frame.grid_rowconfigure(1, weight=1)
        result_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(result_frame, text="Filtered Result",
                     font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, padx=5, pady=(5, 2))

        self._result_canvas = Canvas(result_frame, bg="#1a1a2e", highlightthickness=0)
        self._result_canvas.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

    def _on_compute_fft(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        self._spectrum = compute_spectrum(source)
        self._spectrum_display = spectrum_to_display(self._spectrum)
        self._clicked_points.clear()
        self.points_label.configure(text="Clicked: 0 points")
        self._show_spectrum()

    def _show_spectrum(self):
        if self._spectrum_display is None:
            return
        pil_img = Image.fromarray(self._spectrum_display, mode='L')
        self._spec_photo = ImageTk.PhotoImage(pil_img)
        self._spec_canvas.delete("all")
        self._spec_canvas.create_image(0, 0, anchor="nw", image=self._spec_photo)
        self._spec_canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))

        rows, cols = self._spectrum_display.shape
        center_r, center_c = rows // 2, cols // 2
        for (u, v) in self._clicked_points:
            self._spec_canvas.create_oval(v - 4, u - 4, v + 4, u + 4,
                                          outline="red", width=2)
            mu, mv = 2 * center_r - u, 2 * center_c - v
            self._spec_canvas.create_oval(mv - 4, mu - 4, mv + 4, mu + 4,
                                          outline="cyan", width=2)

    def _on_spectrum_click(self, event):
        if self._spectrum is None:
            return

        canvas_x = self._spec_canvas.canvasx(event.x)
        canvas_y = self._spec_canvas.canvasy(event.y)

        u = int(canvas_y)
        v = int(canvas_x)

        rows, cols = self._spectrum.shape
        if 0 <= u < rows and 0 <= v < cols:
            self._clicked_points.append((u, v))
            self.points_label.configure(text=f"Clicked: {len(self._clicked_points)} points")
            self._show_spectrum()

    def _on_apply_filter(self):
        if self._spectrum is None:
            messagebox.showwarning("No Spectrum", "Click 'Show Spectrum' first.")
            return
        if len(self._clicked_points) == 0:
            messagebox.showwarning("No Points", "Click on noise spikes in the spectrum first.")
            return

        try:
            radius = float(self.radius_var.get())
            order = int(self.order_var.get())
        except ValueError:
            messagebox.showerror("Input Error", "Radius and Order must be valid numbers.")
            return

        ftype = self.filter_type_var.get()
        mask = build_notch_reject_mask(
            self._spectrum.shape, self._clicked_points, radius, ftype, order)

        cleaned = apply_notch_filter(self._spectrum, mask)

        pil_img = Image.fromarray(cleaned, mode='L')
        self._result_photo = ImageTk.PhotoImage(pil_img)
        self._result_canvas.delete("all")
        self._result_canvas.create_image(0, 0, anchor="nw", image=self._result_photo)
        self._result_canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))

        self.workbench.pipeline.push(cleaned, f"Notch {ftype} r={radius}")
        self.workbench.refresh_all_displays()

    def _on_clear_points(self):
        self._clicked_points.clear()
        self.points_label.configure(text="Clicked: 0 points")
        self._show_spectrum()

    def show_image(self, pixel_array):
        if pixel_array is None:
            self._result_canvas.delete("all")
            self._result_photo = None
            return

        display_arr = pixel_array.astype(np.uint8)
        pil_img = Image.fromarray(display_arr, mode='L')
        self._result_photo = ImageTk.PhotoImage(pil_img)
        self._result_canvas.delete("all")
        self._result_canvas.create_image(0, 0, anchor="nw", image=self._result_photo)
        self._result_canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
