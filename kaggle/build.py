"""Builds the folder for `kaggle kernels push`: one self-contained script and its metadata."""

import argparse
import base64
import io
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True, help="Kaggle username")
    parser.add_argument("--config", default="full.yaml", help="file name in configs/")
    # Sources disagree on whether GPU sessions end after 9 or 12 hours; 8 hours is safe in both cases.
    parser.add_argument("--deadline-minutes", type=float, default=480)
    parser.add_argument("--resume", action="store_true", help="mount the output of the previous kernel version")
    args = parser.parse_args()
    if not (ROOT / "configs" / args.config).is_file():
        parser.error(f"configs/{args.config} does not exist")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted([*ROOT.glob("src/reranker/*.py"), *ROOT.glob("configs/*.yaml")]):
            bundle.write(path, path.relative_to(ROOT))

    script = (HERE / "entry.py").read_text()
    script = script.replace("@BUNDLE@", base64.b64encode(archive.getvalue()).decode())
    script = script.replace("@CONFIG@", args.config).replace("@DEADLINE_MINUTES@", str(args.deadline_minutes))
    metadata = json.loads((HERE / "kernel-metadata.json").read_text())
    metadata["id"] = metadata["id"].replace("KAGGLE_USERNAME", args.username)
    if args.resume:
        metadata["kernel_sources"] = [metadata["id"]]

    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    (BUILD / metadata["code_file"]).write_text(script)
    (BUILD / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"built {BUILD} for {metadata['id']}")


if __name__ == "__main__":
    main()
