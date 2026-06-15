import argparse
import re
import shutil
from pathlib import Path
from typing import Tuple


BOX_MODEL_2_RE = re.compile(r'"boxModel"\s*:\s*"?2"?|boxModel\s*=\s*2\b')
IMG_PATH_RE = re.compile(r'img_path\s*=\s*"?([^"\r\n]+?)"?(?:\s+payload=|\s+remote_dir=|\s*$)')
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_LOG_PATH = Path("logs") / "20260523.log"


def desktop_images_dir() -> Path:
    return Path.home() / "Desktop" / "images"


def iter_log_files(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"log path not found: {path}")

    if path.is_file():
        yield path
        return

    for item in sorted(path.glob("*.log")):
        if item.is_file():
            yield item


def read_lines(path: Path):
    for encoding in ("utf-8", "gbk"):
        try:
            return path.read_text(encoding=encoding).splitlines()
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore").splitlines()


def normalize_source_path(raw_path: str) -> Path:
    clean_path = raw_path.strip().strip('"').replace("/", "\\")
    return Path(clean_path)


def find_boxmodel2_paths(log_path: Path):
    found = []
    for log_file in iter_log_files(log_path):
        lines = read_lines(log_file)
        for index, line in enumerate(lines):
            if not BOX_MODEL_2_RE.search(line):
                continue

            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            match = IMG_PATH_RE.search(next_line)
            if match:
                found.append((log_file, index + 2, normalize_source_path(match.group(1))))

    return found


def copy_image_folder(src_dir: Path, dest_root: Path, dry_run: bool = False) -> Tuple[bool, str]:
    if not src_dir.exists():
        return False, f"missing: {src_dir}"

    if not src_dir.is_dir():
        return False, f"not a folder: {src_dir}"

    has_images = any(
        item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
        for item in src_dir.rglob("*")
    )
    if not has_images:
        return False, f"no image files: {src_dir}"

    dest_dir = dest_root / src_dir.name
    if dry_run:
        return True, f"would copy: {src_dir} -> {dest_dir}"

    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True)
    return True, f"copied: {src_dir} -> {dest_dir}"


def main():
    parser = argparse.ArgumentParser(
        description='Copy image folders whose log entry has result={"boxModel":2}.'
    )
    parser.add_argument(
        "log_path",
        nargs="?",
        default=str(DEFAULT_LOG_PATH),
        help="Log file or log folder. Default: logs/20260523.log",
    )
    parser.add_argument(
        "--out",
        default=str(desktop_images_dir()),
        help="Output folder. Default: Desktop/images",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print matched folders, do not copy files.",
    )
    args = parser.parse_args()

    log_path = Path(args.log_path)
    dest_root = Path(args.out)

    try:
        matches = find_boxmodel2_paths(log_path)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    unique_sources = []
    seen = set()
    for log_file, line_no, src_dir in matches:
        key = str(src_dir).lower()
        if key in seen:
            continue
        seen.add(key)
        unique_sources.append((log_file, line_no, src_dir))

    print(f"matched log entries: {len(matches)}")
    print(f"unique folders: {len(unique_sources)}")
    print(f"output folder: {dest_root}")

    copied = 0
    skipped = 0
    for log_file, line_no, src_dir in unique_sources:
        ok, message = copy_image_folder(src_dir, dest_root, dry_run=args.dry_run)
        if ok:
            copied += 1
        else:
            skipped += 1
        print(f"{message}  (from {log_file}:{line_no})")

    action = "would copy" if args.dry_run else "copied"
    print(f"done: {action}={copied}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
