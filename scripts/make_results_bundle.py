"""Zip the experiment outputs for download. Runs on Colab after training (last notebook cell).

  python scripts/make_results_bundle.py --output-root /content/drive/MyDrive/RMSprop-Final-Project/outputs

Creates <output-root>/../rmsprop_results_<UTC time>.zip. It contains:
- the run records, selections.json and runner_log.txt;
- the benchmark summaries;
- the best.pt checkpoint of every run.
Resume-only files (last.pt) are left out. Standard library only, on purpose.
"""
import argparse
import time
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--include-final", action="store_true", help="also include final.pt checkpoints")
    args = parser.parse_args()
    root = Path(args.output_root)
    if not (root / "runs").is_dir():
        raise SystemExit(f"{root}/runs does not exist: nothing to bundle")
    out = root.parent / f"rmsprop_results_{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.zip"
    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix == ".tmp":
                continue
            rel = path.relative_to(root)
            if "ckpt" in rel.parts:  # benchmark checkpoints
                continue
            if rel.parts[0] == "checkpoints":
                keep = path.name == "best.pt" or (args.include_final and path.name == "final.pt")
                if not keep:
                    continue
            bundle.write(path, Path("outputs") / rel)
            count += 1
    print(f"wrote {out} ({count} files, {out.stat().st_size / 1e6:.1f} MB)")
    print("Download this file from Google Drive, then run on the Mac:")
    print(f"  .venv/bin/python scripts/ingest_results.py ~/Downloads/{out.name}")


if __name__ == "__main__":
    main()
