"""Published Core trees advertise the catalog before an installer builds them."""

from pathlib import Path

from agent_core.services.ledger_tools.__main__ import catalog_digest


def test_standalone_catalog_digest() -> None:
    digest = Path(__file__).resolve().parents[3] / "ledger-tools.sha256"
    assert digest.read_text(encoding="ascii") == catalog_digest() + "\n", (
        "Refresh with uv run python -m agent_core.services.ledger_tools --sha256 "
        "> ledger-tools.sha256"
    )
