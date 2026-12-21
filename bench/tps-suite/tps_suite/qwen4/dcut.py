"""Choose the next verify width from completed rounds."""


class DynamicCut:
    def __init__(self, maximum):
        if not 2 <= maximum <= 8:
            raise ValueError("Expected a DFlash width from 2 to 8")
        self.maximum = maximum
        self.width = maximum
        self.estimate = float(maximum)
        self.rounds = 0

    def observe(self, emitted):
        self.rounds += 1
        self.estimate = 0.75 * self.estimate + 0.25 * emitted
        # Periodic full-width rounds let the controller detect longer runs.
        self.width = (
            self.maximum
            if self.rounds % 8 == 0
            else min(self.maximum, max(2, round(self.estimate) + 1))
        )
        return self.width


def row_mask(width, effective_width):
    """Mask the inactive suffix for a kernel that supports a device-side cut."""
    import mlx.core as mx

    return mx.arange(width) < effective_width
