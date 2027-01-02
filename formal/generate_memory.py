"""Regenerate Rust and NumPy kernels without changing the mathlib toolchain."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


root = Path(__file__).resolve().parent
modules = {
    "Memory": "total intensity countDelta slotDelta logRatio probability dockLogRatio pathLog pairDensity",
    "Physics": (
        "atomEnergy capped mayerEnergy interfaceWeight binPosition junction wedge haar floorDensity markDensity "
        "mixtureLog componentLog bond dockWeight translationLimit inSupport mixtureBranch "
        "repeatKernel repeatScore repeatEnergy"
    ),
}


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

    def run(*cmd, **extra_env):
        result = subprocess.run(
            cmd, cwd=root, env=env | extra_env, text=True, stdout=subprocess.PIPE
        )
        if result.returncode:
            raise SystemExit(result.stdout or f"{cmd[0]} failed")
        return result.stdout

    if not run("lean", "--version").startswith("Lean (version 4.37.1,"):
        raise SystemExit("code generation requires Lean 4.37.1")
    if run("leanfran", "--version").strip() != "leanfran 0.32.0 (Lean 4.37.1)":
        raise SystemExit("code generation requires LeanFran 0.32.0")
    for name, exports in modules.items():
        generate(run, name, exports.split(), args.check)


def generate(run, name, exports, check):
    module = f"ReversibleSampling.{name}Core"
    namespace = module + ".F64"
    target = root.parent / "src" / f"{name.lower()}_core.rs"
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
        publish(target, out.read_bytes(), check)
        if name == "Physics":
            python = run("lean", "--run", "EmitVirial.lean", LEAN_PATH=tmp)
            publish(
                root.parent / "tools/inductive/virial_core.py", python.encode(), check
            )


def publish(target, data, check):
    if check:
        if not target.exists() or target.read_bytes() != data:
            raise SystemExit(
                f"stale {target.name}: run python formal/generate_memory.py"
            )
    else:
        target.write_bytes(data)


if __name__ == "__main__":
    main()
