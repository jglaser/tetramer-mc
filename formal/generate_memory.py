"""Regenerate the committed Rust kernel without changing the mathlib toolchain."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


root = Path(__file__).resolve().parent
module = "ReversibleSampling.MemoryCore"
namespace = module + ".F64"
exports = ["total", "intensity", "countDelta", "slotDelta", "logRatio", "probability"]
target = root.parent / "src" / "memory_core.rs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    local = root / ".bootstrap"
    tools = [
        local / "lean-4.37.1-linux/bin",
        local / "leanfran/leanfran-v0.32.0-x86_64-unknown-linux-gnu/bin",
    ]
    env["PATH"] = os.pathsep.join([*(str(p) for p in tools), env["PATH"]])

    def run(*cmd):
        return subprocess.check_output(cmd, cwd=root, env=env, text=True)

    if not run("lean", "--version").startswith("Lean (version 4.37.1,"):
        raise SystemExit("code generation requires Lean 4.37.1")
    if run("leanfran", "--version").strip() != "leanfran 0.32.0 (Lean 4.37.1)":
        raise SystemExit("code generation requires LeanFran 0.32.0")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(*module.split("."))
        obj = Path(tmp) / path.with_suffix(".olean")
        obj.parent.mkdir()
        out = Path(tmp) / target.name
        run("lean", "-o", obj, path.with_suffix(".lean"))
        run(
            "leanfran",
            "--lang",
            "rust",
            "module",
            "generate",
            "--module-name",
            module,
            "--namespace",
            namespace,
            "--roots",
            *(f"{namespace}.{name}" for name in exports),
            "--search-path",
            tmp,
            "--output-file",
            out,
        )
        data = out.read_bytes()
        if args.check:
            if not target.exists() or target.read_bytes() != data:
                raise SystemExit(
                    "stale Rust kernel: run python formal/generate_memory.py"
                )
        else:
            target.write_bytes(data)


if __name__ == "__main__":
    main()
