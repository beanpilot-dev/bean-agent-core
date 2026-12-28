"""Emit the complete catalog used by both Agent and MCP discovery."""

import argparse
import hashlib
import json

from .catalog import manifest


def catalog_digest() -> str:
    """Match the stand-alone launcher's canonical JSON, independent of file formatting."""
    data = json.dumps(manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", action="store_true", help="Print the standalone catalog digest")
    args = parser.parse_args()
    print(catalog_digest() if args.sha256 else json.dumps(manifest(), indent=2, ensure_ascii=False))
