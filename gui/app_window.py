import customtkinter as ctk
from .viewer_tab import ViewerTab
from .filters_tab import FiltersTab
from .histogram_tab import HistogramTab
from .notch_tab import NotchTab
from .roi_tab import ROITab
from .morphology_tab import MorphologyTab
from .pipeline_panel import PipelinePanel
from Core.pipeline import PipelineManager


class ClinicalWorkbench(ctk.CTk):
    """
    Main Application Window.
    Coordinates the GUI layout for Phase 1 and Phase 2, orchestrating all tabs and
    a 'Sequential Enhancement' Pipeline panel side-by-side using CustomTkinter.
    """
    def __init__(self):
        super().__init__()

        self.title("Clinical Image Analysis & Enhancement Workbench")
        self.geometry("1400x820")
        self.minsize(1100, 700)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.pipeline = PipelineManager()
        self._loaded_filepath = None

        self._build_layout()

    def _build_layout(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

        self.tab_view = ctk.CTkTabview(self, corner_radius=10)
        self.tab_view.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)

        self.tab_view.add("Viewer")
        self.tab_view.add("Filters")
        self.tab_view.add("Histogram")
        self.tab_view.add("Notch Filter")
        self.tab_view.add("ROI Analysis")
        self.tab_view.add("Morphology")

        self.viewer_tab = ViewerTab(self.tab_view.tab("Viewer"), self)
        self.viewer_tab.pack(fill="both", expand=True)

        self.filters_tab = FiltersTab(self.tab_view.tab("Filters"), self)
        self.filters_tab.pack(fill="both", expand=True)

        self.histogram_tab = HistogramTab(self.tab_view.tab("Histogram"), self)
        self.histogram_tab.pack(fill="both", expand=True)

        self.notch_tab = NotchTab(self.tab_view.tab("Notch Filter"), self)
        self.notch_tab.pack(fill="both", expand=True)

        self.roi_tab = ROITab(self.tab_view.tab("ROI Analysis"), self)
        self.roi_tab.pack(fill="both", expand=True)

        self.morphology_tab = MorphologyTab(self.tab_view.tab("Morphology"), self)
        self.morphology_tab.pack(fill="both", expand=True)

        self.pipeline_panel = PipelinePanel(self, self)
        self.pipeline_panel.grid(row=0, column=1, sticky="ns", padx=(5, 10), pady=10)

    def refresh_all_displays(self):
        current = self.pipeline.current_image()
        if current is not None:
            self.viewer_tab.show_image(current)
            self.filters_tab.show_image(current)
            self.histogram_tab.show_image(current)
            self.notch_tab.show_image(current)
            self.roi_tab.show_image(current)
            self.morphology_tab.show_image(current)
        self.pipeline_panel.refresh_history()

    def get_active_image(self):
        return self.pipeline.current_image()
