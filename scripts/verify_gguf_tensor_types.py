#!/usr/bin/env python3
"""Read back a tiered GGUF's per-bank types/permutation and check them against the recipe."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402

BANK_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps(_t(\d+))?\.weight$")


def parse_recipe(path: Path) -> list[tuple[re.Pattern[str], str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SystemExit(f"bad recipe line: {line!r}")
        pattern, typ = line.rsplit("=", 1)
        out.append((re.compile(pattern), typ.strip()))
    if not out:
        raise SystemExit("empty recipe")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--recipe", required=True)
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.model)
    recipe = parse_recipe(Path(args.recipe))
    tensors = {t.name: t for t in reader.tensors}
    n_expert = None
    for field in reader.fields.values():
        if field.name.endswith("expert_count"):
            n_expert = int(field.parts[field.data[0]][0])
            break
    if n_expert is None:
        raise SystemExit("model has no expert_count")

    errors = 0
    checked = 0
    bank_names = {}
    for name, t in tensors.items():
        m = BANK_RE.match(name)
        if not m:
            continue
        il, proj, _, tier = m.group(1), m.group(2), m.group(3), m.group(4)
        intended = None
        for pat, typ in recipe:
            if pat.search(name):
                intended = typ
                break
        if intended is None:
            print(f"ERROR {name}: no recipe rule")
            errors += 1
            continue
        actual = t.tensor_type.name.lower()
        if actual != intended.lower():
            print(f"ERROR {name}: type {actual}, recipe {intended}")
            errors += 1
        bank_names.setdefault((il, proj), []).append((int(tier or 0), name))
        checked += 1

    if checked == 0:
        print("ERROR: no expert bank tensors found")
        return 1

    for (il, proj), names in sorted(bank_names.items()):
        names.sort()
        stem = f"blk.{il}.ffn_{proj}_exps"
        perm = tensors.get(f"{stem}.perm")
        if perm is None:
            print(f"ERROR {stem}.perm missing")
            errors += 1
            continue
        p = np.asarray(perm.data).reshape(-1)
        if p.dtype != np.int32 or p.size != n_expert or sorted(p.tolist()) != list(range(n_expert)):
            print(f"ERROR {stem}.perm is not an I32 bijection of len {n_expert}")
            errors += 1
        for tier, _ in names:
            suffix = "" if tier == 0 else f"_t{tier}"
            for kind, dtype in (("map", np.int32), ("mask", np.float32)):
                t = tensors.get(f"{stem}{suffix}.{kind}")
                if t is None:
                    print(f"ERROR {stem}{suffix}.{kind} missing")
                    errors += 1
                    continue
                a = np.asarray(t.data).reshape(-1)
                if a.dtype != dtype or a.size != n_expert:
                    print(f"ERROR {stem}{suffix}.{kind}: dtype {a.dtype} len {a.size}")
                    errors += 1

    print(f"checked {checked} bank tensor(s), {len(bank_names)} projection(s), {errors} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
