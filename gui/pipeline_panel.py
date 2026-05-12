import customtkinter as ctk


class PipelinePanel(ctk.CTkFrame):
    """
    GUI Panel providing the mandatory 'Sequential Enhancement' Mode controls.
    Binds 'Undo' and 'Reset' buttons mapping them to our state array logic securely.
    """
    def __init__(self, parent, workbench):
        super().__init__(parent, width=230, corner_radius=10)
        self.workbench = workbench
        self.grid_propagate(False)

        self._construct_ui()

    def _construct_ui(self):
        header = ctk.CTkLabel(self, text="Enhancement\nPipeline",
                              font=ctk.CTkFont(size=15, weight="bold"))
        header.pack(padx=10, pady=(12, 8))

        self.history_box = ctk.CTkTextbox(self, width=210, state="disabled",
                                          font=ctk.CTkFont(size=11))
        self.history_box.pack(fill="both", expand=True, padx=8, pady=5)

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=8, pady=(5, 10))

        self.btn_undo = ctk.CTkButton(btn_frame, text="Undo Last Step",
                                      command=self._on_undo, width=100,
                                      fg_color="#b05050", hover_color="#904040")
        self.btn_undo.pack(side="left", padx=(0, 4))

        self.btn_reset = ctk.CTkButton(btn_frame, text="Reset",
                                       command=self._on_reset, width=90,
                                       fg_color="#505080", hover_color="#404070")
        self.btn_reset.pack(side="right", padx=(4, 0))

    def refresh_history(self):
        steps = self.workbench.pipeline.get_history()
        self.history_box.configure(state="normal")
        self.history_box.delete("1.0", "end")
        for idx, label in enumerate(steps):
            marker = "→" if idx == len(steps) - 1 else "  "
            self.history_box.insert("end", f"{marker} {idx + 1}. {label}\n")
        self.history_box.configure(state="disabled")

    def _on_undo(self):
        self.workbench.pipeline.undo()
        self.workbench.refresh_all_displays()

    def _on_reset(self):
        self.workbench.pipeline.reset()
        self.workbench.refresh_all_displays()
