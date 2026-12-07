#!/usr/bin/env python3
"""Validate sparkrun recipes and .sparkrun/registry.yaml for this repository."""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def check_recipe(path: Path) -> list[str]:
    errs: list[str] = []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return [f"{path}: root must be a YAML mapping"]

    rev = str(data.get("model_revision") or "")
    if not HEX40.match(rev):
        errs.append(f"{path}: model_revision must be a 40-char git SHA (got {rev!r})")

    container = str(data.get("container") or "")
    if not container.startswith("ghcr.io/"):
        errs.append(f"{path}: container must use a public ghcr.io/ image (got {container!r})")
    if ":" not in container.split("/")[-1]:
        errs.append(f"{path}: container must specify an explicit tag (got {container!r})")

    cmd = str(data.get("command") or "")
    if rev and rev not in cmd:
        errs.append(f"{path}: command must pin snapshot revision {rev}")
    if "--trust-remote-code" in cmd:
        errs.append(f"{path}: --trust-remote-code is not allowed")

    exec_cfg = data.get("executor_config") or {}
    if isinstance(exec_cfg, dict) and exec_cfg.get("volumes"):
        errs.append(f"{path}: host volumes are not allowed in public recipes")
    if data.get("mods"):
        errs.append(f"{path}: mods are not allowed in public recipes")

    return errs


def main() -> int:
    errs: list[str] = []
    reg_path = ROOT / ".sparkrun" / "registry.yaml"
    if not reg_path.exists():
        print("FAIL: missing .sparkrun/registry.yaml", file=sys.stderr)
        return 1
    reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    entries = reg.get("registries") if isinstance(reg, dict) else None
    if not entries:
        errs.append(".sparkrun/registry.yaml: missing registries list")

    recipes_dir = ROOT / "recipes"
    yamls = sorted(recipes_dir.rglob("*.yaml"))
    if not yamls:
        errs.append("recipes/: no recipe YAML files found")
    for y in yamls:
        errs.extend(check_recipe(y))

    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"OK: validated {len(yamls)} recipe(s) and .sparkrun/registry.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
