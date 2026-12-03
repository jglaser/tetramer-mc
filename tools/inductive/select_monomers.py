#!/usr/bin/env python3
"""Symlink the solution-monomer subset of a harvested npz directory.

  select_monomers.py SRC_NPZ_DIR ASSEMBLY_JSON DST_NPZ_DIR [--strict]
--strict keeps only entries whose monomeric assembly is confirmed by software (PISA) as well
as by the authors.
"""
import json
import sys
from pathlib import Path

src, asm, dst = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
strict = "--strict" in sys.argv
dst.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("*.npz")):
    a = asm.get(f.stem)
    if not a or not a["monomer"]:
        continue
    if strict and not any(d and "software" in d for d in a["details"]):
        continue
    link = dst / f.name
    if not link.exists():
        link.symlink_to(f.resolve())
    n += 1
print(n, "monomer entries ->", dst)
