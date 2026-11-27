"""Use the installed router. A short-lived test signal selects automatic cooling."""
import os
import runpy
import sys
import time
from pathlib import Path

signal_dir = Path(os.environ.get("FAN_BENCH_SIGNAL_DIR", Path(__file__).resolve().parent))
signal_file = signal_dir / "automatic.signal"
install = Path.home() / ".local/share/inkling-mlx/bin"
sys.path.insert(0, str(install))
import fan_control

normal_update = fan_control.FanControl.update

async def update(self, loaded):
    try:
        automatic = 0 <= time.time() - signal_file.stat().st_mtime < 12
    except FileNotFoundError:
        automatic = False
    await normal_update(self, 0 if automatic else loaded)
    if automatic and self.status.get("label", "").startswith("Standby"):
        self.status = {"label": "Benchmark: macOS automatic"}

fan_control.FanControl.update = update
runpy.run_path(str(install / "mlx-router.py"), run_name="__main__")
