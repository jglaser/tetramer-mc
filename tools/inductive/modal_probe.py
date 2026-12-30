"""Run crystal-probe thermo windows on Modal, one single-threaded container each.

    CRYSTAL_PROBE=target/release/crystal-probe modal deploy tools/inductive/modal_probe.py
    CRYSTAL_MODAL=1 python tools/inductive/field_crossing.py ... --jobs 1000

Inputs travel as arguments and the trajectory comes back as the return value,
so no volume is needed. Runs are deterministic in the seed: a preempted
container is simply retried. Redeploy after rebuilding the binary.
"""

import os
import subprocess
import tempfile
import zlib
from pathlib import Path

import modal

APP = "crystal-probe"
REMOTE = "/usr/local/bin/crystal-probe"

image = modal.Image.debian_slim()
if modal.is_local():
    image = image.add_local_file(
        os.environ.get("CRYSTAL_PROBE", "target/release/crystal-probe"), REMOTE, copy=True
    )
app = modal.App(APP, image=image)


@app.function(cpu=1, memory=1024, timeout=24 * 3600, retries=3, max_containers=1000, block_network=True)
def thermo(files: dict[str, bytes], schedule: str, seed: int) -> str:
    binary = os.environ.get("CRYSTAL_PROBE", REMOTE)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, data in files.items():
            (folder / name).write_bytes(zlib.decompress(data))
        (folder / "schedule.json").write_text(schedule)
        cmd = [binary, "thermo", folder, folder / "schedule.json", str(seed)]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def pack(folder):
    return {
        f"{k}.json": zlib.compress((Path(folder) / f"{k}.json").read_bytes())
        for k in ("shape", "endpoint", "cell")
    }


def submit(folder, schedule, seed):
    """Blocking call from a driver thread; returns the JSON-lines output."""
    return modal.Function.from_name(APP, "thermo").remote(pack(folder), schedule, seed)
