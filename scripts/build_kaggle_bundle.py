import argparse
import hashlib
import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from hm4.data import SPLIT_MANIFEST_PATH, compute_file_sha256

BUNDLE_MANIFEST_FILENAME = "hm4_bundle_manifest.json"
DEFAULT_OUTPUT_DIR = Path("build/kaggle/hm4-code")

logger = logging.getLogger(__name__)


def collect_bundle_sources() -> list[Path]:
    """List the repository files that hosted runs need: package code, configs and the split.

    Returns:
        Repository-relative paths in sorted order.
    """
    return sorted(
        [*Path("src/hm4").glob("*.py"), *Path("config").rglob("*.toml"), SPLIT_MANIFEST_PATH]
    )


def compute_bundle_sha256(file_hashes: dict[str, str]) -> str:
    """Fingerprint a bundle from the hashes of its files.

    Args:
        file_hashes: Mapping from bundle-relative path to file SHA256.

    Returns:
        The SHA256 of the sorted mapping serialized as JSON.
    """
    return hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()


def build_bundle(output_dir: Path, dataset_id: str) -> str:
    """Copy hosted-run sources into a fresh Kaggle dataset directory with a hash manifest.

    Args:
        output_dir: Generated bundle directory, replaced on every build.
        dataset_id: Kaggle dataset ID such as `owner/hm4-code`.

    Returns:
        The bundle SHA256 that hosted notebooks must verify.
    """
    shutil.rmtree(output_dir, ignore_errors=True)
    file_hashes = {}
    for source in collect_bundle_sources():
        target = output_dir / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        file_hashes[source.as_posix()] = compute_file_sha256(target)
    bundle_sha256 = compute_bundle_sha256(file_hashes)
    manifest = {
        "bundle_sha256": bundle_sha256,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": file_hashes,
    }
    (output_dir / BUNDLE_MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n")
    dataset_metadata = {
        "title": dataset_id.split("/")[1],
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (output_dir / "dataset-metadata.json").write_text(json.dumps(dataset_metadata, indent=2) + "\n")
    return bundle_sha256


def main() -> None:
    """Build the private Kaggle code bundle and log its hash."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Build the private Kaggle code bundle.")
    parser.add_argument("--dataset-id", required=True, help="Kaggle dataset ID, owner/slug")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    bundle_sha256 = build_bundle(arguments.output_dir, arguments.dataset_id)
    logger.info("Built %s with bundle SHA256 %s", arguments.output_dir, bundle_sha256)


if __name__ == "__main__":
    main()
