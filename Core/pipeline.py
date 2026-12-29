class PipelineManager:
    """
    Manages the 'Sequential Enhancement' pipeline with full Undo, Redo,
    Step-Jump, and Original Reference tracking.
    """

    def __init__(self):
        self._original = None
        self._stack = []
        self._labels = []
        self._redo_stack = []
        self._redo_labels = []

    def set_original(self, image, label="Loaded Image"):
        self._original = image.copy()
        self._stack = [image.copy()]
        self._labels = [label]
        self._redo_stack = []
        self._redo_labels = []

    def push(self, image, description):
        self._stack.append(image.copy())
        self._labels.append(description)
        self._redo_stack.clear()
        self._redo_labels.clear()

    def current_image(self):
        if len(self._stack) == 0:
            return None
        return self._stack[-1].copy()

    def original_image(self):
        if self._original is None:
            return None
        return self._original.copy()

    def can_undo(self):
        return len(self._stack) > 1

    def can_redo(self):
        return len(self._redo_stack) > 0

    def undo(self):
        if len(self._stack) > 1:
            self._redo_stack.append(self._stack.pop())
            self._redo_labels.append(self._labels.pop())
        return self.current_image()

    def redo(self):
        if len(self._redo_stack) > 0:
            self._stack.append(self._redo_stack.pop())
            self._labels.append(self._redo_labels.pop())
        return self.current_image()

    def jump_to(self, index):
        """Rolls the active stack back to the specified 0-based history index."""
        idx = int(index)
        if idx < 0 or idx >= len(self._stack):
            return self.current_image()
        while len(self._stack) - 1 > idx:
            self.undo()
        return self.current_image()

    def reset(self):
        if self._original is not None:
            self._stack = [self._original.copy()]
            self._labels = [self._labels[0] if self._labels else "Loaded Image"]
            self._redo_stack.clear()
            self._redo_labels.clear()
        return self.current_image()

    def get_history(self):
        return list(self._labels)

    def has_image(self):
        return len(self._stack) > 0

    def depth(self):
        return len(self._stack)
