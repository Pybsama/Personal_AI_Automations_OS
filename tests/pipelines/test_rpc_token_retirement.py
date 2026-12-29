"""The host retires a run's tokens however the run ends (#294)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from paa.pipelines.run_tokens import TokenLedger, TokenVerificationError

from .test_rpc_reshaped import _host
from .test_run_tokens import _claims

if TYPE_CHECKING:
    from pathlib import Path

    from paa.ledger.store import LedgerStore


@pytest.mark.parametrize("ending", [None, RuntimeError("boom"), asyncio.CancelledError()])
async def test_a_finished_run_leaves_no_live_bearer(
    ledger: LedgerStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: BaseException | None,
) -> None:
    tokens = TokenLedger()
    host, _, _, run_id = _host(ledger, tmp_path, verifier=tokens)
    live = tokens.mint(_claims(run_id=run_id))
    expired = tokens.mint(_claims(run_id=run_id, expires_at=1.0))
    other = tokens.mint(_claims())

    async def drive(*_: Any) -> Any:
        assert tokens.verify(live.bearer, run_id)  # valid while running
        if ending is not None:
            raise ending
        return "done"

    monkeypatch.setattr(host, "_drive", drive)
    if ending is None:
        assert await host.run("go") == "done"
    else:
        with pytest.raises(type(ending)):
            await host.run("go")

    with pytest.raises(TokenVerificationError) as refused:
        tokens.verify(live.bearer, run_id)
    assert refused.value.reason == "revoked"
    with pytest.raises(TokenVerificationError) as gone:
        tokens.verify(expired.bearer, run_id)
    assert gone.value.reason != "expired"  # the registry row was dropped
    assert tokens.verify(other.bearer, other.claims.run_id)  # other runs keep theirs
