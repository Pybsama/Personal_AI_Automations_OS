"""The memory hub behind the pipeline facade's recall/remember doors (#407).

The built-in pipeline's facade (:class:`paa.pipelines.builtin.BuiltinPipelineFacade`)
serves its ``recall``/``remember`` capabilities from this module: one object the
runtime composes over the doors the coder tools already use
(:class:`paa.memory.facts.FactRepository` for reads, the cold lake plus
:class:`~paa.memory.creator.MemoryCreator` for writes) so planner/worker/critic
stages and any dispatched sub-agent share the memory hub rather than only the
chat door.

The seam is protocol-typed, not class-typed: the facade's constructor parameter
is :class:`paa.pipelines.builtin.MemoryHub`, a structural protocol stated where
it is depended on (the same discipline as ``PipelineHost``/``SubRunExecutor``).
This class is the shipped implementation; it deliberately imports nothing from
``paa.pipelines`` — the memory layer does not know the door exists, and the door
does not reach past the contract. ``paa.pipelines`` therefore gains no import
edge on this module at runtime; the type relationship is structural only.

Both behaviours mirror the coder tools' semantics
(``paa/coder/runtime_tools.py``), not the chat door's:

* :meth:`remember` is the coder ``remember_fact`` write path — ADR-0022's
  cold-lake-first discipline. The assertion is filed as a ``cold_lake_signals``
  row (this module's own channel), claimed, and extracted by the creator, so
  the fact carries a real ``source_signal_id`` and the memory is replayable
  like every other memory in the system. The chat door's ``kind`` split
  (user/assistant, episodic-only for the model's own words) is chat's policy
  about *conversational* roles; an agent's assertion through this door is the
  coder's shape — free text the rules extract, quarantined on contradiction,
  reported as ``ignored`` when they cannot.
* :meth:`recall` is the coder ``recall_facts`` ladder — entity resolution
  first, keyword search second, vector fallback third (degrade-never-raise),
  confidence decayed at read time, retention touched after.

The facade validates the call's parameters (the typed-door convention); this
module's methods assume a validated call and fail loudly on garbage rather
than silently re-validating behind the door's back.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import TYPE_CHECKING, Any

import structlog

from paa.memory.creator import MemoryCreator, ProcessingOutcome, SignalEnvelope
from paa.memory.facts import Fact, FactRepository
from paa.memory.touch import touch_recalled
from paa.models.base import redact
from paa.storage.coldlake.signals import Signal, SignalRepository
from paa.storage.relational.database import dumps, to_iso, utc_now

if TYPE_CHECKING:
    from collections.abc import Mapping

    from paa.storage.relational.base import RelationalBackend

__all__ = ["PIPELINE_CHANNEL", "MemoryHub"]

log = structlog.get_logger(__name__)

#: The cold-lake channel the pipeline door's assertions arrive on. A channel
#: of its own, for the same reason the coder's is its own: the hub's writes are
#: attributable in the cold lake, and their idempotency key cannot collide
#: with another channel's (the unique index is over ``(channel, external_id)``).
PIPELINE_CHANNEL = "pipeline"

#: How long to wait for a signal another worker claimed to settle before
#: logging the row as still in flight. Mirrors the coder tool's constants: the
#: daemon's ingestion loop runs every second, so this is generous for the
#: common case and short enough that a stuck row does not hang the call.
_SETTLE_TIMEOUT_SECONDS = 2.0
_SETTLE_POLL_SECONDS = 0.05


def _external_id(text: str) -> str:
    """The cold-lake idempotency key for one assertion (ADR-0022).

    The digest of the text, so the same assertion is always the same row:
    ``cold_lake_signals`` is unique on ``(channel, external_id)``, so a retried
    write re-uses the signal it filed the first time instead of filing a second
    one. The assertion itself is the thing being made idempotent, so it is what
    the key is derived from — a per-run id would depend on the caller
    remembering to supply one, and pipeline code is not a reliable source of
    ids either.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{PIPELINE_CHANNEL}:{digest}"


class MemoryHub:
    """The runtime's memory substrate behind the facade's memory doors.

    Composed by :meth:`paa.runtime.Runtime.build` over the same pieces the
    coder tools reach through — the runtime's database, its configured
    :class:`MemoryCreator`, and a :class:`SignalRepository` over the
    deployment's blob store — and handed to the orchestrator, which threads
    it into every facade it mints. Recall's vector fallback carries the
    runtime's ``vector_store``/``embedder`` pair (the same embedder the sink
    writes with); when either is absent the fallback returns the
    keyword-only result, because a fallback that became a hard dependency
    would make recall *less* reliable than before it existed.
    """

    def __init__(
        self,
        db: RelationalBackend,
        *,
        creator: MemoryCreator,
        signals: SignalRepository,
        vector_store: Any = None,
        embedder: Any = None,
    ) -> None:
        self._db = db
        self._creator = creator
        self._signals = signals
        self._vector_store = vector_store
        self._embedder = embedder

    # -- the read door -------------------------------------------------------

    async def recall(self, query: str, *, k: int = 10) -> list[dict[str, Any]]:
        """Read memory back through the coder ``recall_facts`` ladder.

        Entity resolution first, keyword search second, vector fallback third —
        none alone covers everything, which is why the coder tool tiers them
        and why this door tiers them identically. Every fact returned carries
        the decayed effective confidence (the repository decays at read time;
        the vector tier hydrates through ``get_fact``, never the frozen
        snapshot in the vector payload), and the retention clocks of the facts
        returned are advanced — a recall is the one write a read performs
        (:func:`paa.memory.touch.touch_recalled`).
        """
        repo = FactRepository(self._db)
        facts: list[Fact] = []
        entity = await repo.resolve_entity(query)
        if entity is not None:
            facts = await repo.query_facts(entity_id=entity.id, limit=k)
        if not facts:
            facts = await repo.search_facts_by_text(query, limit=k)
        if not facts:
            facts = await self._vector_fallback(query, k)

        await touch_recalled(self._db, [f.id for f in facts])
        return [
            {
                "entity": f.entity_name or f.entity_id,
                "predicate": f.predicate,
                "object_value": f.object_value,
                "confidence": f.confidence,
                "domain": f.domain,
            }
            for f in facts
        ]

    async def _vector_fallback(self, query: str, limit: int) -> list[Fact]:
        """Vector tier, run only when both keyword tiers found nothing.

        Mirrors the coder tool's ``_vector_fallback`` (PLAN:integration-fix:
        P004, ADR-0039): embed the query, search the active-facts collection,
        map the hits through ``get_fact`` so the confidence is the decayed
        value derived from the live row, never the enqueue-time snapshot
        frozen in the vector payload. The collection constant is imported at
        call time so a minimal install without the vector extra still imports
        this module. Degrade, never raise — a missing backend, an import or
        embed or search failure, or a hit with no live row all return the
        keyword-only result (empty here, by construction). Superseded hits
        are skipped: a fallback must not resurrect a belief a newer version
        replaced.
        """
        if self._vector_store is None or self._embedder is None:
            return []
        try:
            from paa.storage.vector import ACTIVE_FACTS

            vector = (await self._embedder.embed([query]))[0]
            hits = await self._vector_store.search(ACTIVE_FACTS.name, vector, limit=limit)
        except Exception as exc:
            log.warning("memory_hub.vector_search_failed", error=redact(str(exc)))
            return []
        repo = FactRepository(self._db)
        facts: list[Fact] = []
        for hit in hits:
            fact = await repo.get_fact(str(hit.id))
            if fact is None or fact.superseded_by is not None:
                continue
            facts.append(fact)
        return facts

    # -- the write door ------------------------------------------------------

    async def remember(self, fact: Mapping[str, Any]) -> None:
        """Write one free-text assertion into long-term memory (ADR-0022).

        The write goes through the cold lake: the assertion is filed as a
        ``cold_lake_signals`` row first, then claimed and turned into facts by
        the creator in one ownership discipline — exactly the coder
        ``remember_fact`` path, on this door's own channel. The caller gets
        ``None`` (the facade protocol's shape); the outcome is the durable
        record the substrate already keeps — the row's ``sync_status`` and,
        when the rules extracted, the facts themselves — and is logged here,
        because a quarantined or ignored assertion is a value to report, not
        an exception to raise. Genuine database faults raise, as mutations
        must.

        Idempotence is the assertion's own digest: a retried write re-uses the
        row it filed the first time and reports what the row says, never a
        duplicate fact. A row another worker (the daemon's ingestion loop)
        claimed first is waited for briefly and reported as it stands.
        """
        text = fact.get("text")
        if not isinstance(text, str) or not text.strip():
            # Unreachable through the facade, which validates the call's
            # params before delegating; stated here so a direct caller with
            # garbage fails loudly at the door it walked through rather than
            # filing "null" in the cold lake.
            raise ValueError("remember requires a non-empty 'text' string")
        text = text.strip()

        external_id = _external_id(text)
        recorded = await self._signals.record(
            PIPELINE_CHANNEL, dumps(text), external_id=external_id
        )
        signal = recorded.signal

        if signal.sync_status == "unprocessed" and await self._claim(signal.id):
            # The claim is ours. The creator's commit flips the row to
            # 'processed' in the same transaction as the facts, so the daemon
            # cannot re-claim it afterwards.
            outcome, fact_ids, entity_ids = await self._process(signal, text, external_id)
            settled = await self._signals.get(signal.id)
            if settled is not None:
                signal = settled
            replay = False
        else:
            # Either this write is a retry of one that already settled, or
            # the daemon claimed the row first. Neither is a reason to write
            # the facts a second time.
            signal = await self._await_settled(signal.id)
            outcome, fact_ids, entity_ids = await self._settled_outcome(signal)
            replay = True

        log.info(
            "memory_hub.remember",
            channel=PIPELINE_CHANNEL,
            outcome=outcome,
            facts_written=len(fact_ids),
            entities_touched=list(entity_ids),
            requires_human_attestation=outcome == ProcessingOutcome.QUARANTINED.value,
            source_signal_id=signal.id,
            idempotent_replay=replay,
        )

    async def _claim(self, signal_id: str) -> bool:
        """Take exclusive ownership of one cold-lake row (ADR-0022).

        The same conditional ``UPDATE`` the coder tool takes: it fires only
        while the row is still ``unprocessed``, and the lease stamp it writes
        is the stamp the creator's stranded-claim sweep reads, so the daemon
        cannot steal an in-flight claim mid-call. Whoever wins writes the
        facts; the loser writes nothing.
        """
        changed = await self._db.execute(
            "UPDATE cold_lake_signals SET sync_status = 'processing', processed_at = ? "
            "WHERE id = ? AND sync_status = 'unprocessed'",
            (to_iso(utc_now()), signal_id),
        )
        return changed == 1

    async def _process(
        self, signal: Signal, text: str, external_id: str
    ) -> tuple[str, list[str], list[str]]:
        """Turn the claimed signal into facts, and report what happened.

        The envelope is the cold-lake row: ``persisted=True`` is what makes
        the creator write the fact's ``source_signal_id`` and close the row
        out. ``raw`` is the assertion as it was spoken, not the JSON the row
        stores, so the creator's containment check sees the original bytes.
        """
        envelope = SignalEnvelope(
            id=signal.id,
            channel=PIPELINE_CHANNEL,
            payload=text,
            raw=text,
            external_id=external_id,
            received_at=signal.received_at,
            persisted=True,
        )
        try:
            result = await self._creator.process_signal(envelope)
        except Exception:
            # The claim is ours and the facts are not written. Hand the row
            # back: a row stuck in 'processing' is invisible to every
            # poller, and the cold lake is the source of truth for this
            # assertion.
            await self._signals.release(signal.id)
            raise
        return (
            result.outcome.value,
            list(result.facts_written),
            list(result.entities_touched),
        )

    async def _await_settled(self, signal_id: str) -> Signal:
        """Wait, briefly, for a signal another worker claimed to settle."""
        deadline = time.monotonic() + _SETTLE_TIMEOUT_SECONDS
        while True:
            current = await self._signals.get(signal_id)
            if current is None:  # pragma: no cover - the row was just written
                raise KeyError(f"cold-lake signal {signal_id} vanished")
            if current.sync_status != "processing":
                return current
            if time.monotonic() >= deadline:
                return current
            await asyncio.sleep(_SETTLE_POLL_SECONDS)

    async def _settled_outcome(self, signal: Signal) -> tuple[str, list[str], list[str]]:
        """What a signal that is not ours says about itself.

        ``processing``/``unprocessed`` mean the fact is not in memory *yet*;
        ``pending`` is the honest word for both. Every other status is the
        verdict the creator recorded — and a ``processed`` row is read back
        through its own facts, so a retry of an already-settled write counts
        the facts that are there rather than reporting none.
        """
        status = signal.sync_status
        if status in ("processing", "unprocessed"):
            return "pending", [], []
        if status == "quarantined":
            return ProcessingOutcome.QUARANTINED.value, [], []
        if status == "malformed":
            return ProcessingOutcome.MALFORMED.value, [], []

        facts = await FactRepository(self._db).facts_by_source_signal(signal.id)
        if not facts:
            return ProcessingOutcome.IGNORED.value, [], []
        return (
            ProcessingOutcome.PROCESSED.value,
            [f.id for f in facts],
            [f.entity_id for f in facts],
        )
