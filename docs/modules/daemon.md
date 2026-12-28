# Module: Daemon (`src/paa/daemon.py`)

## Module identity

- **Name:** Daemon
- **Path:** `src/paa/daemon.py`
- **Main responsibility:** The background runtime — boot recovery plus six supervised loops (dispatch, ingestion, maintenance, reflection, allocation, watchdog) over one shared `Runtime`.
- **Architectural layer:** Runtime / background
- **Entrypoints:** `Daemon.start()`, `Daemon.stop()`, `Daemon.run_forever()`
- **Public interfaces:** `Daemon`
- **Other modules that depend on it:** `cli/main.py` (`paa serve`), `runtime.py` (`Runtime.boot_recovery`)

## Purpose and responsibilities

Makes the runtime *ambient* rather than one-shot (`daemon.py` module docstring).
Boot recovery runs first, before any new work is accepted (RFC §7). Loops are
independently supervised; one failing loop does not stop the others. Shutdown is
cooperative via an `asyncio.Event`.

## Internal implementation

### Loops (`src/paa/daemon.py:184`–`:714`)
- **Dispatch** (0.5s interval): `claim_batch=4` messages from
  `StreamName.ORCHESTRATOR_CORE`; runs each via `runtime.run(cid)`; `ack` on
  success, `nack` on failure (`src/paa/daemon.py:250`) — a failed task also
  emits the redacted `failure` push (`src/paa/daemon.py:238`). If `runtime.queue is None`, sleeps
  (`src/paa/daemon.py:194`).
- **Ingestion** (1.0s): `MemoryCreator.run_batch(limit=25)` drains unprocessed
  signals into hot serving (`src/paa/daemon.py:263`); also drains the
  pending-embedding backlog (`src/paa/daemon.py:272`).
- **Maintenance** (6h): `MemoryCurator.run_maintenance` — decay, prune-edges,
  consolidate, orphans, reconcile-vectors, analyze — after one initial
  interval (`src/paa/daemon.py:277`). The first tick is a dry-run preview;
  only a clean complete preview consumes the flag so the next tick deletes
  (`src/paa/daemon.py:622`, `src/paa/daemon.py:636`). Curator construction
  failure falls back to a bare `DecaySweeper.sweep()` honouring the same
  preview discipline (`src/paa/daemon.py:598`). The operator runbook —
  first-tick preview, snapshot-before-delete, cold-lake replay restore —
  lives in `docs/operations/deployment-and-runtime.md` (*Memory curation*).
- **Reflection** (weekly, polled hourly): `_run_reflection_tick` runs the
  improvement reflection pass when due, serialized after the maintenance
  prune by the shared `_curation_lock` (`src/paa/daemon.py:306`).
- **Allocation** (60s): one attention-allocation pass per interval when
  `allocator.enabled` (ADR-0036); disabled (the default), the tick returns
  without touching the `workers:alloc` queue (`src/paa/daemon.py:360`).
- **Watchdog** (60s, stale after 300s): `StallWatchdog.check()` over the
  ledger's open lineages; a stalled lineage pushes `blocked_on_operator`
  once per stall — the once-per-stall marker is only set when the push
  actually went out, and reset on recovery (`src/paa/daemon.py:702`).

### Supervision (`src/paa/daemon.py:167`)
`_supervise(name, loop)` restarts on unexpected error after 1s; `CancelledError`
propagates.

### Shutdown (`src/paa/daemon.py:133`)
`stop()` sets `self._stop`, cancels tasks, awaits drain. `run_forever()` blocks
on the event (`src/paa/daemon.py:157`).

### Collaborators (`src/paa/daemon.py:431`)
`_memory_creator()` builds `MemoryCreator(self._rt.db)`; unavailable degrades
to `None` (ingestion skipped). The ambient push notifier is resolved from the
runtime or built from settings (`_resolve_notifier`, `src/paa/daemon.py:753`).

## Inputs and outputs

| Operation | Input | Output | Side effects |
|---|---|---|---|
| `Daemon.start()` | Runtime | — | runs boot recovery; launches 6 loops |
| `_dispatch_loop()` | — | claimed count | runs tasks via `Runtime.run()`; pushes `failure` on task failure |
| `_ingestion_loop()` | — | processed count | creates facts/entities from signals |
| `_maintenance_loop()` | — | — | evicts stale facts |
| `_reflection_loop()` | — | — | runs the weekly reflection pass when due |
| `_allocation_loop()` | — | allocation result | reorders the `workers:alloc` queue when enabled |
| `_watchdog_loop()` | — | `StallVerdict` | pushes `blocked_on_operator` on ledger stalls |
| `Daemon.stop()` | — | — | cancels loops, awaits drain |

## Dependencies and connections

| Component | Relationship | Why | Source |
|---|---|---|---|
| `Daemon` → `Runtime` | `boot_recovery()`, `run()`, `queue`, `agents` | Drive the runtime | `src/paa/daemon.py:66` |
| `Daemon` → `MemoryCreator` | `run_batch()` | Ingest signals | `src/paa/daemon.py:245` |
| `Daemon` → `MemoryCurator` | `run_maintenance()` | Curate memory (decay, prune, consolidate, orphans, reconcile, analyze) | `src/paa/daemon.py:631` |
| `Daemon` → `PushNotifier` (`paa.ambient.notify`) | `notify_async()` via `_emit_push()` | Operator alerts: `failure` on dispatch failure, `blocked_on_operator` on stalls | `src/paa/daemon.py:768` |
| `cli.main serve` → `Daemon` | `Daemon(rt)`, `start()`/`stop()` | `paa serve` | `cli/main.py:1288` |
| `Runtime.build` → boot recovery | `orchestrator.boot()` | Recovery at boot | `runtime.py:1355` |

## Runtime behavior

- Boot recovery is a precondition of serving, not a background chore (`src/paa/daemon.py:6`).
- Claiming (not just reading) means a crash mid-task leaves the message
  reclaimable (`src/paa/daemon.py:10`).
- Each loop is supervised independently (`src/paa/daemon.py:17`).
- Every push send is policy-gated (`should_push`: master switch, per-case
  gate, quiet hours) and off the event loop via `asyncio.to_thread`
  (`src/paa/daemon.py:768`); a stall alerts only once per stall, and only
  when the push actually went out (`src/paa/daemon.py:746`).

## Failure behavior

- Loop exception → logged, restarted after 1s (`src/paa/daemon.py:176`).
- Task run exception → logged, message nacked (redelivery up to
  `max_delivery_attempts`) (`src/paa/daemon.py:237`).
- Ingestion failure → logged, skipped (`src/paa/daemon.py:266`).
- Maintenance failure → logged, skipped (`src/paa/daemon.py:293`).
- Watchdog failure → logged, skipped (`src/paa/daemon.py:713`).
- Push send failure → logged, contained; a suppressed or refused stall
  push is retried on later ticks while the stall persists
  (`src/paa/daemon.py:785`).
- Recovery enqueue failure → logged, non-fatal (`recovery.py:1363`).

## Modification impact

- Loop intervals are constructor params (`src/paa/daemon.py:69`–`:83`).
- Adding a loop means adding to `start()`'s task list and `stop()` handling.
- Tests: daemon exercised via `tests/integration/` (16 tests per README).

## Known gaps

- No dedicated daemon test suite beyond integration.
- No observable loop health endpoints beyond `/health`.

## Related documents

- [`runtime/background-jobs-and-events.md`](../runtime/background-jobs-and-events.md) — daemon loops and recovery.
- [`modules/ledger.md`](ledger.md) — recovery sweep.
- [`modules/memory.md`](memory.md) — MemoryCreator, DecaySweeper.
- [`operations/deployment-and-runtime.md`](../operations/deployment-and-runtime.md) — `paa serve`.
