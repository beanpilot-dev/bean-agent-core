"""Read-only ledger inspection and preflight reporting."""

import logging
import os
import time
from datetime import date
from pathlib import PurePosixPath

from .beancount import Beancount, _cfg, _repo_path
from .ledger_calendar import context_day
from .ledger_paths import has_direct_include, loaded_sources_cover, sidecar_target_file
from .preflight_context import DayFacts, build_ledger_context
from .types import LedgerConfig, PreflightResult

logger = logging.getLogger(__name__)


def include_line(entry_path: str, sidecar_main_path: str) -> str:
    relative = os.path.relpath(
        sidecar_main_path, start=PurePosixPath(entry_path).parent.as_posix()
    ).replace(os.sep, "/")
    return f'include "{relative}"'


def check_sidecar_include(workspace: str, ledger_config: LedgerConfig | None = None) -> bool:
    config = _cfg(ledger_config)
    if not config.managed:
        return True
    assert config.sidecar_main_path is not None
    try:
        with open(_repo_path(workspace, config.entry_path)) as handle:
            return has_direct_include(
                handle.read(), include_line(config.entry_path, config.sidecar_main_path)
            )
    except OSError:
        return False


def preflight_report(
    workspace: str, ledger_config: LedgerConfig | None = None, *, as_of: date | None = None,
    include_context: bool = True,
) -> PreflightResult:
    """Validate exactly the snapshot that subsequent read and prepare tools see."""
    config = _cfg(ledger_config)
    timings: dict[str, float] = {}
    validation_started = time.perf_counter()
    if config.managed and not check_sidecar_include(workspace, config):
        assert config.sidecar_main_path is not None
        sidecar_include = include_line(config.entry_path, config.sidecar_main_path)[9:-1]
        return PreflightResult(
            status="SETUP_REQUIRED",
            action=f'Add include "{sidecar_include}" to {config.entry_path}',
            timings_ms={"validation": _elapsed_ms(validation_started)},
        )
    target = sidecar_target_file(config) if config.managed else None
    target_path = _repo_path(workspace, target) if target else None
    populated = bool(target_path and os.path.isfile(target_path) and os.path.getsize(target_path))
    if populated and config.sidecar_main_path and target and not has_direct_include(
        _read_target(workspace, config.sidecar_main_path),
        f'include "{os.path.basename(target)}"',
        allow_glob=True,
    ):
        # Never send disconnected content to the model or attach it during a later write.
        return PreflightResult(
            status="ERROR",
            target=target,
            errors="Existing monthly sidecar is outside the active ledger",
            timings_ms={"validation": _elapsed_ms(validation_started)},
        )
    clean, output = Beancount.bean_check(workspace, config)
    timings["validation"] = _elapsed_ms(validation_started)
    parsed = Beancount.parsed_ledger(workspace, config)
    required = [path for path in (config.sidecar_main_path, target if populated else None) if path]
    if required and not loaded_sources_cover(workspace, parsed, required):
        return PreflightResult(
            status="ERROR",
            target=target,
            errors="Required sidecar is outside the active ledger",
            timings_ms=timings,
        )
    unchecked = parsed.options.get("plugin_processing_mode") == "raw"
    balance_errors_only = (
        not clean
        and os.environ.get("BEANPILOT_BEANCOUNT_VALIDATE_MODE") != "cli"
        and parsed.balance_errors_only
    )
    day = as_of or context_day()
    status = PreflightResult(
        status="CLEAN" if clean else "ERROR",
        target=target,
        ledger_meta={"as_of": day.isoformat()},
        errors=output.strip() if not clean else None,
        balance_errors_only=balance_errors_only,
        validation_unchecked=unchecked,
        timings_ms=timings,
    )
    if not include_context:
        return status
    try:
        context = build_ledger_context(
            parsed.entries,
            as_of=day,
            account_types=parsed.account_types,
            target=target or "",
            raw_text=_read_target(workspace, target) if target else "",
            bean_check_passed=clean and not unchecked,
            timings_ms=timings,
            facts=(
                parsed.index(DayFacts, DayFacts)
                if clean and not unchecked and not parsed.errors
                else None
            ),
        )
    except Exception as error:
        logger.warning(
            "preflight optional context failed section=ledger_context error_type=%s",
            type(error).__name__,
        )
        return status
    return PreflightResult(
        status="CLEAN" if clean else "ERROR",
        target=target,
        accounts=[account.account_name for account in parsed.account_index],
        accounts_by_type=context["accounts"],
        prompt_accounts=context["prompt_accounts"],
        accounts_scope=context["accounts_scope"],
        accounts_complete=context["accounts_complete"],
        prompt_accounts_omitted=context["prompt_accounts_omitted"],
        accounts_truncated=context["accounts_truncated"],
        accounts_omitted=context["accounts_omitted"],
        errors=output.strip() if not clean else None,
        balance_errors_only=balance_errors_only,
        validation_unchecked=unchecked,
        recent=context["recent_ledger_text"].get("text", ""),
        ledger_meta=context["ledger_meta"],
        balance_snapshot=context["balance_snapshot"],
        flow_summary=context["flow_summary"],
        recent_activity=context["recent_activity"],
        recent_ledger_text=context["recent_ledger_text"],
        timings_ms=timings,
    )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _read_target(workspace: str, target: str) -> str:
    try:
        with open(_repo_path(workspace, target), encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""
