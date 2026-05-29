from typing import Tuple

class Animator:
    @staticmethod
    def lerp_bbox(current: Tuple[int, int, int, int], target: Tuple[int, int, int, int], t: float = 0.1) -> Tuple[int, int, int, int]:
        """
        Asymptotic linear interpolation for bounding boxes.
        t: interpolation factor per frame (0 < t <= 1).
        Provides a very smooth 'ease-out' cinematic feel automatically.
        """
        # Ensure we actually reach the target and don't get stuck due to integer truncation
        def move_toward(c, tg):
            diff = tg - c
            if abs(diff) < 1:
                return tg
            
            step = diff * t
            
            # Enforce at least 1 pixel movement to prevent Zeno's paradox stalling
            if 0 < step < 1:
                step = 1
            elif -1 < step < 0:
                step = -1
                
            return int(c + step)
            
        return tuple(move_toward(c, tg) for c, tg in zip(current, target))
