"""Generate isolated scDesign3 scenarios with a new random seed.

This copies the repository simulation generator/config to an output folder and
changes only ``scdesign3.random_seed`` in that copy, leaving tracked benchmark
data untouched. The generated ``results/scenario*/data.h5ad`` can be passed to
``validate_heldout_seed.py`` for fresh-model evaluation.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("scenarios", nargs="+", type=int)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    template_dir = args.workdir / "generator"
    template_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / "simulation" / "generate_data.R", template_dir)
    yaml_text = (repo / "simulation" / "scenarios.yaml").read_text()
    old_seed = "  random_seed: 42"
    if yaml_text.count(old_seed) != 1:
        raise RuntimeError("Expected exactly one configured simulation seed")
    (template_dir / "scenarios.yaml").write_text(
        yaml_text.replace(old_seed, f"  random_seed: {args.seed}")
    )

    for scenario in args.scenarios:
        name = f"scenario{scenario}"
        out = template_dir / "results" / name / "data.h5ad"
        if out.exists():
            print(f"Using existing {out}")
            continue
        print(f"Generating seed={args.seed} {name}", flush=True)
        log = args.workdir / f"{name}.log"
        with log.open("w") as handle:
            subprocess.run(
                ["Rscript", str(template_dir / "generate_data.R"), name],
                cwd=template_dir,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print(f"Saved {out}; log={log}", flush=True)


if __name__ == "__main__":
    main()
