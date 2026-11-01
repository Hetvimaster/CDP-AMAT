"""
ingest/02_download_tier2.py

Download + extract the English judgment tar for the given years.
Idempotent: skips years that are already extracted.

Usage:
    python ingest/02_download_tier2.py --years 2018
    python ingest/02_download_tier2.py --years 2017 2018 2019
"""
import argparse
import subprocess
import tarfile
from pathlib import Path

BUCKET = "s3://indian-supreme-court-judgments"
REGION = "ap-south-1"


def download_year(year: int, raw_dir: Path) -> None:
    ydir = raw_dir / f"year={year}"
    tar_path = ydir / "english.tar"
    out_dir = ydir / "english"
    done_flag = ydir / ".extracted"

    if done_flag.exists():
        print(f"[{year}] already extracted -> {out_dir}")
        return

    ydir.mkdir(parents=True, exist_ok=True)
    if not tar_path.exists():
        src = f"{BUCKET}/data/tar/year={year}/english/english.tar"
        print(f"[{year}] downloading {src}")
        subprocess.run(
            ["aws", "s3", "cp", src, str(tar_path), "--no-sign-request", "--region", REGION],
            check=True,
        )

    print(f"[{year}] extracting {tar_path.name} ...")
    out_dir.mkdir(exist_ok=True)
    with tarfile.open(tar_path) as tf:
        # filter="data" blocks path traversal / unsafe members (Python 3.12+)
        try:
            tf.extractall(out_dir, filter="data")
        except TypeError:  # older Python without the filter argument
            tf.extractall(out_dir)

    files = [p for p in out_dir.rglob("*") if p.is_file()]
    pdfs = [p for p in files if p.suffix.lower() == ".pdf"]
    size_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"[{year}] {len(files)} files ({len(pdfs)} PDFs), {size_mb:,.0f} MB")
    for p in files[:3]:
        print("   e.g.", p.relative_to(out_dir))
    done_flag.touch()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--raw-dir", default="data/raw")
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    for y in args.years:
        download_year(y, raw)


if __name__ == "__main__":
    main()