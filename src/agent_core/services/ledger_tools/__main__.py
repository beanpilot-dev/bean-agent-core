"""Emit the complete catalog used by both Agent and MCP discovery."""

import json

from .catalog import manifest

if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2, ensure_ascii=False))
