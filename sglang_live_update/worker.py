"""Bind the transaction protocol to the scheduler and detokenizer."""

import sys

import msgspec
from sglang.srt.live_update.worker import SchedulerAdapter

from sglang_live_update import recorder, swap
from sglang_live_update.manager import RankUpdater
from sglang_live_update.source_tree import _module


def init_rank(scheduler, rank):
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput
    from sglang.srt.utils.common import TypeBasedDispatcher

    from sglang_live_update.host import default_kernel_adapters

    recorder.bind_process(recorder.ProcessRole.RANK, rank)
    adapter = SchedulerAdapter(scheduler)
    for group in (
        getattr(scheduler, "tp_group", None),
        getattr(scheduler, "attn_tp_group", None),
    ):
        comm = getattr(group, "ca_comm", None)
        if (
            getattr(comm, "_supports_graph_inputs", False)
            and not getattr(comm, "disabled", True)
            and not hasattr(comm, "stash_graph_inputs")
        ):
            raise RuntimeError("Live update requires isolated all-reduce graph inputs")
    adapter.rank = rank
    adapter.updater = RankUpdater(
        rank,
        adapter,
        default_kernel_adapters(),
        generation=recorder.generation(),
        snapshot_fn=recorder.serving_snapshot,
    )
    adapter.dispatcher = TypeBasedDispatcher(
        [(LiveUpdateWorkerReqInput, adapter.handle_step)]
    )
    return adapter


_pending = _committed = None


def handle_detokenizer_live_update(req):
    """One pending change, one undo slot. Commit replaces the slot only on finalize."""
    global _pending, _committed
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    def reply(ok=True, **extra):
        return LiveUpdateWorkerReqOutput(
            rid=req.rid, replies=[dict(tx_id=req.tx_id, ok=ok, **extra)]
        )

    step = req.step.removeprefix("detokenizer_")
    if step == "snapshot":
        return reply(record=msgspec.to_builtins(recorder.serving_snapshot()))
    try:
        if _pending:
            tx, journal, undo = _pending
            if tx != req.tx_id:
                raise RuntimeError("Detokenizer transaction already active")
            if step == "finalize":
                _committed = None if undo else (tx, journal)
            elif step == "abort":
                swap.revert(journal)
            elif step == ("undo" if undo else "swap"):
                return reply()
            else:
                raise RuntimeError(f"Unexpected step: {step}")
            _pending = None
        elif step == "swap":
            journal = swap.apply_files(
                req.files,
                req.old_files,
                req.files,
                lambda p: sys.modules.get(_module(p)),
            )
            _pending = (req.tx_id, journal, False)
        elif step == "undo":
            if not _committed or _committed[0] != req.stash_epoch:
                raise RuntimeError("Detokenizer undo epoch mismatch")
            _pending = (req.tx_id, swap.revert(_committed[1]), True)
        elif step not in ("abort", "finalize"):
            raise RuntimeError(f"Unknown step: {step}")
        return reply()
    except Exception as exc:
        return reply(False, error=f"{type(exc).__name__}: {exc}")


detokenizer_snapshot = handle_detokenizer_live_update
