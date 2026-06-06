import numpy as np
from abc import ABC, abstractmethod

class BaseEffect(ABC):
    """
    Abstract base class for all effects.
    """
    
    @abstractmethod
    def process(self, roi: np.ndarray) -> np.ndarray:
        """
        Processes the Region of Interest (ROI).
        Must return an array of the exact same shape.
        """
        pass
