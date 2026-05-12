import numpy as np


class PipelineManager:
    """
    Manages exactly the 'Sequential Enhancement' requirements.
    Allows modifications to be iteratively stacked safely into a traceable history queue.
    """
    def __init__(self):
        self._original = None
        self._stack = []
        self._labels = []

    def set_original(self, image):
        self._original = image.copy()
        self._stack = [image.copy()]
        self._labels = ["Loaded Image"]

    def push(self, image, description):
        self._stack.append(image.copy())
        self._labels.append(description)

    def current_image(self):
        if len(self._stack) == 0:
            return None
        return self._stack[-1].copy()

    def undo(self):
        if len(self._stack) > 1:
            self._stack.pop()
            self._labels.pop()
        return self.current_image()

    def reset(self):
        if self._original is not None:
            self._stack = [self._original.copy()]
            self._labels = ["Loaded Image"]
        return self.current_image()

    def get_history(self):
        return list(self._labels)

    def has_image(self):
        return len(self._stack) > 0

    def depth(self):
        return len(self._stack)
