import customtkinter as ctk
from tkinter import messagebox
from PIL import Image, ImageTk
import numpy as np

from Core.filters import (
    build_average_kernel,
    build_gaussian_kernel,
    apply_smoothing,
    apply_edge_detection,
    apply_median_filter,
)


class FiltersTab(ctk.CTkFrame):
    """
    GUI Tab for Spatial Filtering exactly aligned with Phase 1 Section 2 criteria.
    Links kernel sizes/inputs (e.g., Gaussian Variance) to core logic without built-in usage.
    """
    def __init__(self, parent, workbench):
        super().__init__(parent, fg_color="transparent")
        self.workbench = workbench
        self._photo_ref = None
        self._edge_h_ref = None
        self._edge_v_ref = None
        self._edge_m_ref = None

        self._construct_ui()

    def _construct_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(1, weight=1)

        controls = ctk.CTkFrame(self, width=260, corner_radius=8)
        controls.grid(row=0, column=0, rowspan=2, sticky="ns", padx=5, pady=5)
        controls.grid_propagate(False)

        title = ctk.CTkLabel(controls, text="Spatial Filters",
                             font=ctk.CTkFont(size=15, weight="bold"))
        title.pack(padx=10, pady=(10, 8))

        type_label = ctk.CTkLabel(controls, text="Filter Type:")
        type_label.pack(padx=10, pady=(5, 2), anchor="w")
        self.filter_var = ctk.StringVar(value="Average")
        self.filter_menu = ctk.CTkOptionMenu(
            controls,
            values=["Average", "Gaussian", "Median", "Sobel", "Prewitt"],
            variable=self.filter_var,
            command=self._on_filter_type_changed,
            width=200,
        )
        self.filter_menu.pack(padx=10, pady=2)

        size_label = ctk.CTkLabel(controls, text="Kernel Size:")
        size_label.pack(padx=10, pady=(10, 2), anchor="w")
        self.size_var = ctk.StringVar(value="3")
        self.size_menu = ctk.CTkOptionMenu(
            controls,
            values=["3", "5", "7", "9", "11"],
            variable=self.size_var,
            width=200,
        )
        self.size_menu.pack(padx=10, pady=2)

        self.sigma_label = ctk.CTkLabel(controls, text="Gaussian Variance (σ²):")
        self.sigma_label.pack(padx=10, pady=(10, 2), anchor="w")
        self.sigma_entry = ctk.CTkEntry(controls, placeholder_text="1.0", width=200)
        self.sigma_entry.pack(padx=10, pady=2)
        self.sigma_entry.insert(0, "1.0")

        self.edge_mode_label = ctk.CTkLabel(controls, text="Edge Display:")
        self.edge_mode_label.pack(padx=10, pady=(10, 2), anchor="w")
        self.edge_mode_var = ctk.StringVar(value="Combined")
        self.edge_mode_menu = ctk.CTkOptionMenu(
            controls,
            values=["Horizontal", "Vertical", "Combined"],
            variable=self.edge_mode_var,
            width=200,
        )
        self.edge_mode_menu.pack(padx=10, pady=2)

        self.btn_apply = ctk.CTkButton(controls, text="Apply Filter",
                                       command=self._on_apply, width=200, height=38,
                                       font=ctk.CTkFont(size=13, weight="bold"))
        self.btn_apply.pack(padx=10, pady=(20, 5))

        self._toggle_controls()

        from tkinter import Canvas
        self._canvas = Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self._canvas.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=5, pady=5)

    def _on_filter_type_changed(self, _val):
        self._toggle_controls()

    def _toggle_controls(self):
        choice = self.filter_var.get()
        is_gaussian = (choice == "Gaussian")
        is_edge = (choice in ("Sobel", "Prewitt"))

        if is_gaussian:
            self.sigma_label.pack(padx=10, pady=(10, 2), anchor="w")
            self.sigma_entry.pack(padx=10, pady=2)
        else:
            self.sigma_label.pack_forget()
            self.sigma_entry.pack_forget()

        if is_edge:
            self.edge_mode_label.pack(padx=10, pady=(10, 2), anchor="w")
            self.edge_mode_menu.pack(padx=10, pady=2)
            self.size_menu.pack_forget()
            self.size_var.set("3")
        else:
            self.edge_mode_label.pack_forget()
            self.edge_mode_menu.pack_forget()
            if not self.size_menu.winfo_ismapped():
                self.size_menu.pack(padx=10, pady=2)

        self.btn_apply.pack_forget()
        self.btn_apply.pack(padx=10, pady=(20, 5))

    def _on_apply(self):
        source = self.workbench.get_active_image()
        if source is None:
            messagebox.showwarning("No Image", "Please load an image first from the Viewer tab.")
            return

        choice = self.filter_var.get()
        k_size = int(self.size_var.get())

        try:
            if choice == "Average":
                kernel = build_average_kernel(k_size)
                result = apply_smoothing(source, kernel)
                desc = f"Average Filter {k_size}x{k_size}"
                self.workbench.pipeline.push(result, desc)
                self.workbench.refresh_all_displays()

            elif choice == "Gaussian":
                raw_sigma = self.sigma_entry.get().strip()
                try:
                    sigma_val = float(raw_sigma)
                except ValueError:
                    messagebox.showerror("Input Error", "Variance must be a number.")
                    return
                if sigma_val <= 0:
                    messagebox.showerror("Input Error", "Variance must be positive.")
                    return
                kernel = build_gaussian_kernel(k_size, sigma_val)
                result = apply_smoothing(source, kernel)
                desc = f"Gaussian {k_size}x{k_size} σ²={sigma_val}"
                self.workbench.pipeline.push(result, desc)
                self.workbench.refresh_all_displays()

            elif choice == "Median":
                result = apply_median_filter(source, k_size)
                desc = f"Median Filter {k_size}x{k_size}"
                self.workbench.pipeline.push(result, desc)
                self.workbench.refresh_all_displays()

            elif choice in ("Sobel", "Prewitt"):
                operator = choice.lower()
                edges_h, edges_v, edges_combined = apply_edge_detection(source, operator)
                mode = self.edge_mode_var.get()

                if mode == "Horizontal":
                    result = edges_h
                elif mode == "Vertical":
                    result = edges_v
                else:
                    result = edges_combined

                desc = f"{choice} Edges ({mode})"
                self.workbench.pipeline.push(result, desc)
                self.workbench.refresh_all_displays()

        except Exception as exc:
            messagebox.showerror("Filter Error", f"An error occurred:\n{exc}")

    def show_image(self, pixel_array):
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

        from PIL import Image, ImageTk
        pil_img = Image.fromarray(display_arr.astype(np.uint8), mode='L')
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        self._canvas.configure(scrollregion=(0, 0, pil_img.width, pil_img.height))
