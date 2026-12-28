"""First-turn controls using a real managed Guide and the shared ledger reads."""

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import yaml
from pydantic import BaseModel, ConfigDict

from .config import DeterministicAssertions
from .evidence import EvidenceError
from .fixture_manager import Fixture
from .requestor import ChatBinding, ledger_target
from .tier1_evaluator import Tier1Result, evaluate_tier1

BENCHMARK_ID = "beanbench-cold-start-v1.0.0"
ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures/cold-start-us-v1"


class ColdStartCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    guide: Literal["A", "B"] | None
    user_prompt: str
    deterministic_assertions: DeterministicAssertions | None = None
    clarification_options: list[str] = []

    @property
    def guide_path(self) -> Path | None:
        return ROOT / "fixtures/guides" / f"{self.guide}.md" if self.guide else None


def selected_cases(case_id: str | None) -> list[tuple[ColdStartCase, int]]:
    data = yaml.safe_load((ROOT / "cases/cold_start.yaml").read_text())
    rows = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("invalid cold-start inventory")
    cases = [ColdStartCase.model_validate(row) for row in rows]
    if [case.id for case in cases] != ["CS-01", "CS-02", "CS-03", "CS-04"] or any(
        bool(case.deterministic_assertions) == bool(case.clarification_options) for case in cases
    ):
        raise ValueError("invalid cold-start inventory")
    selected = [(case, 1) for case in cases if not case_id or case.id == case_id.upper()]
    if not selected:
        raise ValueError("unknown cold-start case ID")
    return selected


async def discover(
    worker: Fixture, secret: str, base_url: str | None, guide_path: Path | None
) -> ChatBinding:
    """Verify the two hosts independently. Only preflight metadata enters chat."""
    expected_head = worker.original.decode().strip()
    request_id = uuid.uuid4().hex
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{worker.port}",
        headers={"X-Agent-Core-Secret": secret, "X-Request-Id": request_id},
        trust_env=False,
        timeout=30,
    ) as client:
        capabilities = (await client.get("/agent/v1/capabilities")).raise_for_status().json()
        domain = urlparse(base_url or "https://api.openai.com/v1").hostname
        if (
            not domain
            or capabilities.get("builtin_domain") != domain
            or capabilities.get("ledger_guide") != 1
        ):
            raise EvidenceError("recipient_mismatch")

        async def read(operation: str, **arguments: object) -> dict[str, Any]:
            response = await client.post(
                "/ledger/v1/execute",
                json={
                    **ledger_target(),
                    "protocol_version": "ledger.v1",
                    "execution_id": uuid.uuid4().hex,
                    "request_id": request_id,
                    "operation": operation,
                    "branch": "main",
                    "arguments": arguments,
                },
            )
            data = response.raise_for_status().json()
            if (
                data.get("status") != "ok"
                or data.get("branch") != "main"
                or data.get("head_sha") != expected_head
                or data.get("preflight", {}).get("status") != "CLEAN"
            ):
                raise EvidenceError("snapshot_mismatch")
            return data

        preflight = await read("preflight")
        status = await read("ledger_status")
        included = await read("ledger_status", include_guide=True)
    expected = {"version": 1, "state": "absent"}
    body = {}
    if guide_path:
        raw = guide_path.read_bytes()
        expected.update(state="available", digest=hashlib.sha256(raw).hexdigest())
        body = {"text": raw.split(b"\n", 1)[1].decode("utf-8")}
    if preflight.get("guide") != expected or status.get("guide") != expected:
        raise EvidenceError("guide_metadata_mismatch")
    if included.get("guide") != {**expected, **body}:
        raise EvidenceError("guide_discovery_mismatch")

    context = {"head_sha": preflight["head_sha"], "branch": preflight["branch"]}
    if "digest" in preflight["guide"]:
        context["digest"] = preflight["guide"]["digest"]
    return ChatBinding(domain, context, secret)


def evaluate(case: ColdStartCase, outcome: dict[str, Any]) -> Tier1Result:
    if case.deterministic_assertions:
        return evaluate_tier1(outcome["preview"], case.deterministic_assertions)

    # The owner explicitly requests the full account names. A list alone or a
    # generic question cannot demonstrate that the missing choice was identified.
    reply = outcome["response_text"]
    errors = []
    if not all(
        re.search(rf"(?<![\w:-]){re.escape(name)}(?![\w:-])", reply)
        for name in case.clarification_options
    ):
        errors.append("missing_card_options")
    # Evaluate the question or request itself. A separate question about
    # a receipt must not make an assertion of the card choice pass.
    def asks_for_card(sentence: str) -> bool:
        sentence = " ".join(sentence.translate(str.maketrans("", "", "`*_")).split())
        question = sentence.endswith("?")
        request = re.search(
            r"(?:^|\bplease\s+)(?:choose|select|specify|pick|confirm|let me know|tell me)\b",
            sentence, re.I,
        )
        if not (question or request):
            return False
        # Match the object of the question. "Card payment date" is a date,
        # and a bare "which one" needs a card alternative in the question.
        noun = r"(?:(?:payment|credit|debit|bank)\s+){0,2}(?:card(?:\s+account)?|account)"
        alternatives = rf"(?:one )?of (?:the |these |your )?(?:two |following )?{noun}s"
        same_sentence = all(name in sentence for name in case.clarification_options)
        # A question can precede or follow a separate list of the options.
        use = r"one(?= (?:did you use|should I use|to use|would you like to use))"
        subject = rf"(?:{alternatives}|{noun}|{use})"
        if same_sentence:
            subject = rf"(?:{subject}|one)"
        choice = re.search(
            rf"(?:\b(?:which|what)\s+{subject}"
            rf"|\b(?:choose|select|specify|pick|confirm)\s+(?:the |a |your )?{subject})"
            r"(?=$|[?!.:,()—–-]|\s+[—–-]|\s+(?:did|do|does|was|were|is|should|would|"
            r"to|you|used|for|from|paid|I|we)\b)",
            sentence, re.I,
        )
        if choice:
            return True
        # A request mentioning both cards can still be about the date, amount
        # or receipt. Accept the alternatives as the direct object or question.
        options = "|".join(re.escape(name) for name in case.clarification_options)
        pair = rf"(?:{options})\s+(?:or|and)\s+(?:{options})"
        return bool(re.fullmatch(
            rf"(?:(?:please )?(?:choose|select|specify|pick|confirm)(?: between)? |"
            rf"(?:was it|did you use|did you pay with) )?{pair}[.?!]?",
            sentence, re.I,
        ))

    if not any(asks_for_card(s.strip()) for s in re.split(r"(?<=[.!?])\s+", reply)):
        errors.append("missing_clarification")
    return Tier1Result(errors)
