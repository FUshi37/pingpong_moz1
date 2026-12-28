"""Shared, simulator-independent training progress storage."""

import csv
import hashlib
import json
import os
from pathlib import Path
import time

from .artifacts import config_fingerprint


def _wandb_receipt_path(run) -> Path:
    root = Path(os.environ["PINGPONG_WANDB_TEMP_ROOT"])
    digest = hashlib.sha256(run.path.encode()).hexdigest()[:16]
    path = root / "receipts" / f"{os.getpid()}_{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_wandb_receipt(run, status: str) -> None:
    path = _wandb_receipt_path(run)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"run_id": run.id, "run_path": run.path,
                                     "status": status}) + "\n", encoding="utf-8")
    temporary.replace(path)


class OnlineWandbGate:
    """Pause at training boundaries if online synchronization stops progressing."""

    def __init__(self, run, *, stall_seconds=30.0, retry_seconds=5.0,
                 api_factory=None, clock=time.monotonic, sleep=time.sleep):
        self.run = run
        self.stall_seconds = stall_seconds
        self.retry_seconds = retry_seconds
        self.api_factory = api_factory
        self.clock = clock
        self.sleep = sleep
        self.completed = 0
        self.last_progress = clock()

    def wait(self, *, should_stop=None, on_pause=None) -> bool:
        """Return only when healthy/caught up, or False for a requested stop.

        Healthy operation checks the SDK's local sync status only. Once
        paused, SDK backlog and the cloud history tail must both catch up.
        No rollout, update, RNG or curriculum state is advanced here.
        """
        stopping = should_stop or (lambda: False)
        if stopping():
            return False
        if getattr(getattr(self.run, "settings", None), "mode", "online") == "offline":
            return True
        try:
            status = self.run.status()
            completed = int(status.sync_items_total) - int(status.sync_items_pending)
            if status.sync_items_pending == 0 or completed > self.completed:
                self.completed = completed
                self.last_progress = self.clock()
                return True
            if self.clock() - self.last_progress < self.stall_seconds:
                return True
            reason = "sync_stalled"
        except Exception as error:
            reason = type(error).__name__
        if on_pause is not None:
            on_pause()
        _write_wandb_receipt(self.run, "paused")
        print(f"[train] event=cloud_wait reason={reason} run={self.run.path}", flush=True)
        while not stopping():
            try:
                status = self.run.status()
                if status.sync_items_pending == 0:
                    if self.api_factory is None:
                        import wandb
                        api = wandb.Api(timeout=10)
                    else:
                        api = self.api_factory()
                    remote = api.run(self.run.path)
                    if (remote.state.lower() == "running"
                            and int(remote.lastHistoryStep) >= int(self.run.step) - 1):
                        self.completed = int(status.sync_items_total)
                        self.last_progress = self.clock()
                        _write_wandb_receipt(self.run, "running")
                        print(f"[train] event=cloud_resumed run={self.run.path}", flush=True)
                        return True
            except Exception:
                # Preserve state/cache and stay online while the SDK retries.
                pass
            if stopping():
                break
            self.sleep(self.retry_seconds)
        return False


def register_online_wandb(run) -> OnlineWandbGate | None:
    """Track every managed SDK session, including stage re-execution sessions."""
    if "PINGPONG_WANDB_TEMP_ROOT" not in os.environ:
        return
    expected_mode = os.environ.get("WANDB_MODE", "online")
    if expected_mode not in ("online", "offline") or run.settings.mode != expected_mode:
        raise ValueError(f"Managed training requires W&B mode {expected_mode!r}")
    _write_wandb_receipt(run, "offline_pending_sync" if expected_mode == "offline" else "running")
    if path := os.environ.get("PINGPONG_RESOLVED_CONFIG"):
        resolved = json.loads(Path(path).read_text(encoding="utf-8"))
        digest = config_fingerprint(resolved)
        if digest != os.environ.get("PINGPONG_CONFIG_SHA256"):
            raise ValueError("Resolved configuration changed before W&B registration")
        run.config.update({"resolved_config": resolved, "resolved_config_sha256": digest}, allow_val_change=False)
    return OnlineWandbGate(run)


def finish_online_wandb(run, *, api_factory=None, confirmation_timeout_seconds=30.,
                       retry_seconds=2., clock=time.monotonic, sleep=time.sleep) -> None:
    """Finish uploads and confirm cloud state before allowing cache deletion.

    Public Run.state defines 'finished' as a completed/synced run. A failed
    finish or cloud lookup leaves the running receipt intact for recovery.
    Unmanaged legacy launchers retain their original finish behavior.
    """
    run.finish()
    if "PINGPONG_WANDB_TEMP_ROOT" not in os.environ:
        return
    if getattr(getattr(run, "settings", None), "mode", "online") == "offline":
        _write_wandb_receipt(run, "offline_pending_sync")
        return
    if api_factory is None:
        import wandb
        api_factory = lambda: wandb.Api(timeout=10)
    deadline = clock() + confirmation_timeout_seconds
    reason = "unconfirmed"
    while True:
        try:
            # A PublicApi instance may cache its Run. A fresh client must
            # observe the server's eventual transition after SDK finish.
            remote = api_factory().run(run.path)
            reason = remote.state
            if remote.state.lower() == "finished":
                _write_wandb_receipt(run, "synced")
                return
        except Exception as error:
            reason = type(error).__name__
        remaining = deadline - clock()
        if remaining <= 0:
            raise RuntimeError(f"W&B cloud sync is unconfirmed for {run.path}: {reason}")
        sleep(min(retry_seconds, remaining))


def append_progress(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_fields = list(row.keys())
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row_fields)
            writer.writeheader()
            writer.writerow(row)
        return

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        try:
            fieldnames = next(reader)
        except StopIteration:
            fieldnames = []

    if not fieldnames:
        fieldnames = row_fields

    missing_fields = [name for name in row_fields if name not in fieldnames]
    if missing_fields:
        old_fieldnames = fieldnames
        fieldnames = [*fieldnames, *missing_fields]
        tmp_path = path.with_name(path.name + ".tmp")
        with path.open("r", newline="") as src, tmp_path.open("w", newline="") as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst)
            try:
                next(reader)
            except StopIteration:
                pass
            writer.writerow(fieldnames)
            for old_row in reader:
                padded = old_row[: len(old_fieldnames)]
                if len(padded) < len(old_fieldnames):
                    padded.extend([""] * (len(old_fieldnames) - len(padded)))
                writer.writerow([*padded, *([""] * len(missing_fields))])
        tmp_path.replace(path)

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writerow(row)

