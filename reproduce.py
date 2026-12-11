"""Run the study analyses from a checkout with the active Python interpreter."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ANALYSES = {
    "phantom": {
        "evaluate_phantom": "phantom_features", "evaluate_label_refinement": "label_refinement",
        "audit_refinement_rounds": "refinement_rounds", "evaluate_glove_splits": "glove_ridge",
    },
    "motion": {
        "verify_mppi": "motion_replay", "reconstruct_waypoints": "waypoints",
        "compare_mppi_costs": "control_costs", "verify_mppi_heading": "heading_costs",
    },
}
DEFAULT_GROUPS = ("verify", "clinical", "phantom", "motion", "model", "sync")


def check_identical(reference: Path, generated: Path) -> None:
    """Check the generated table or manifest against the version distributed with the paper."""
    if reference.read_bytes() != generated.read_bytes():
        raise ValueError(f"Output differs from {reference.relative_to(ROOT)}: {generated}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="all",
                        choices=("all", *DEFAULT_GROUPS, "train", "manuscript"))
    parser.add_argument("--output", type=Path, default=ROOT / "build", help="Directory for generated files.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="PyTorch inference/training device.")
    parser.add_argument("--threads", type=int, default=2, help="Number of CPU math-library threads.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    output = args.output.resolve()
    # Keep generated files separate from the tracked evidence used for comparison.
    protected = [ROOT / path for path in ("paper", "data", "code", "results", "docs", ".git")]
    if output == ROOT or any(output.is_relative_to(path) for path in protected):
        parser.error("Choose build/ or a separate output directory.")
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS=str(args.threads),
                       MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))

    def run(script: str, *flags, log: str | None = None) -> None:
        """Stream or capture one analysis; an unsuccessful command stops dependent checks."""
        command = [sys.executable, "-u", str(ROOT / "code" / f"{script}.py"), *map(str, flags)]
        print(f"Running {script}" + (f" → {output / log}" if log else ""), flush=True)
        if log is None:
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
        else:
            with (output / log).open("w", encoding="utf-8") as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, check=True)

    for group in DEFAULT_GROUPS if args.group == "all" else (args.group,):
        if group == "verify":
            for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
                expected, name = line.split(maxsplit=1)
                if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
            run("verify_data")
        elif group == "clinical":
            run("clinical_windows", log="clinical_checkpoint.txt")
            run("evaluate_clinical", "--latex-table", output / "clinical_agreement.tex",
                "--figure", output / "clinical_agreement.pdf", log="clinical_agreement.csv")
            check_identical(ROOT / "results/clinical_agreement.csv", output / "clinical_agreement.csv")
            check_identical(ROOT / "paper/tables/clinical_agreement.tex", output / "clinical_agreement.tex")
            run("evaluate_clinical_thresholds", log="clinical_thresholds.txt")
        elif group in ANALYSES:
            for script, name in ANALYSES[group].items():
                run(script, log=f"{name}.txt")
        elif group == "model":
            run("verify_checkpoint", log="checkpoint.txt")
            run("evaluate_stgcn_splits", "--device", args.device, "--checkpoint-only", "--split-diagnostics",
                "--reconstructed-manifest", output / "split.csv", log="split.txt")
            check_identical(ROOT / "data/reconstructed_seed42_split.csv", output / "split.csv")
        elif group == "sync":
            run("sync_phantom", output / "sensors")
        elif group == "train":
            run("train_clinical_expert", output / "clinical_expert_held_out.csv", "--device", args.device,
                log="clinical_expert_training.txt")
            for name, flags in (("record", ["--historical-refit"]), ("record_fixed", ["--mixed-refit"]),
                                ("grouped", []), ("fold_targets", ["--fold-targets"])):
                run("evaluate_stgcn_splits", "--device", args.device, *flags, log=f"train_{name}.txt")
        elif group == "manuscript":
            tectonic = shutil.which("tectonic")
            if tectonic is None:
                parser.error("Install Tectonic to compile the manuscript.")
            subprocess.run([tectonic, "--outdir", str(output), "main.tex"], cwd=ROOT / "paper", check=True)
    print(f"Completed {args.group}. Output directory: {output}")


if __name__ == "__main__":
    main()
