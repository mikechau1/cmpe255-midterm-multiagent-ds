"""Download and verify UCI Adult Income raw files into data/raw/.

Supports direct download from the UCI Machine Learning Repository archive with
an OpenML fallback (data_id=1590, version=2). Writes or verifies SHA-256
checksums in data/raw/checksums.sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
FILES = ("adult.data", "adult.test", "adult.names")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_from_uci(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "dsagent-fetcher/1.0"})
    print(f"Downloading {UCI_ZIP_URL} ...")
    with urllib.request.urlopen(req, timeout=60) as resp:
        zbytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        for fname in FILES:
            (dest_dir / fname).write_bytes(zf.read(fname))
            print(f"Extracted {dest_dir / fname}")


def fallback_openml(dest_dir: Path) -> None:
    from sklearn.datasets import fetch_openml

    print("UCI download failed; falling back to OpenML (data_id=1590)...")
    bunch = fetch_openml(data_id=1590, as_frame=True)
    df = bunch.frame.copy()
    # OpenML adult has 48842 rows: first 32561 match adult.data, rest adult.test
    cols = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
        "class",
    ]
    df.columns = cols
    int_cols = [
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ]
    for col in cols:
        if col in int_cols:
            df[col] = df[col].astype("Int64")
        else:
            df[col] = df[col].astype(object).fillna("?").astype(str).str.strip()
    train_df = df.iloc[:32561]
    test_df = df.iloc[32561:]
    dest_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(dest_dir / "adult.data", index=False, header=False)
    with (dest_dir / "adult.test").open("w", encoding="utf-8", newline="\n") as f:
        f.write("|1x3 Cross validator\n")
        test_df.to_csv(f, index=False, header=False)
    (dest_dir / "adult.names").write_text(
        "UCI Adult Census Income dataset (OpenML id=1590, version=2, 48842 rows)\n",
        encoding="utf-8",
    )


def write_checksums(dest_dir: Path) -> Path:
    lines = []
    for fname in FILES:
        p = dest_dir / fname
        lines.append(f"{sha256_file(p)}  {fname}")
    ck = dest_dir / "checksums.sha256"
    ck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ck


def verify_checksums(dest_dir: Path) -> bool:
    ck = dest_dir / "checksums.sha256"
    if not ck.exists():
        return False
    for line in ck.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split()
        p = dest_dir / fname
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr)
            return False
        actual = sha256_file(p)
        if actual != expected:
            print(f"MISMATCH {fname}: expected {expected}, got {actual}", file=sys.stderr)
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify UCI Adult raw files.")
    parser.add_argument("--dest", default="data/raw", help="Destination directory")
    parser.add_argument("--pin", action="store_true", help="Write/update checksums.sha256")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing checksums")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    if args.verify_only:
        ok = verify_checksums(dest_dir)
        print("Checksums OK" if ok else "Checksums FAILED")
        return 0 if ok else 1

    if not all((dest_dir / f).exists() for f in FILES):
        try:
            download_from_uci(dest_dir)
        except Exception as exc:
            print(f"UCI download error: {exc}", file=sys.stderr)
            fallback_openml(dest_dir)

    ck = dest_dir / "checksums.sha256"
    if args.pin or not ck.exists():
        ck = write_checksums(dest_dir)
        print(f"Pinned checksums to {ck}")
    else:
        if not verify_checksums(dest_dir):
            return 1
        print("Existing files verified against checksums.sha256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
