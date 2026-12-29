"""Observe a POSIX child without changing preprocessing or granting admission.

The existing preparer flushes "[n/N] recording: status". Optional stage/count
lines are for an operational caller that can actually observe those stages.
No raw child output or filenames are written to the progress journal.
"""
import hashlib
import json
import os
import queue
import re
import selectors
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from seizure_v2.common import write_json

RECORD = re.compile(r"\[(\d{1,7})/(\d{1,7})\] (.{1,160}): (prepared|excluded|reused)")
STAGE = re.compile(r"PROGRESS (metadata|download|convert|manifest|verify) (\d{1,15})")
DONE = re.compile(r"DONE ([a-f0-9]{32}) ([a-f0-9]{64})")
TASK = re.compile(r"TASK_STAGE (child_started|session_verified|mac_proof_verified|observation_verified)")
ERROR = re.compile(r"(TimeoutError|OSError|ValueError|RuntimeError|ConnectionError):.*")


class Journal:
    """One pending snapshot at most. A blocked disk must never delay child cleanup."""
    def __init__(self, path, writer):
        self.path = path
        self.writer = writer
        self.pending = queue.Queue(maxsize=1)
        self.failed = False
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        while not self.stop.is_set() or not self.pending.empty():
            try:
                snapshot = self.pending.get(timeout=.02)
            except queue.Empty:
                continue
            try:
                self.writer(self.path, snapshot)
            except Exception:
                self.failed = True

    def put(self, snapshot):
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        self.pending.put_nowait(snapshot)


def observe(command, directory, request, *, total, timeout, stall, writer=write_json):
    """Run one trusted child, recording progress with a fresh caller-generated nonce.

    A DONE line binds a *synthetic* completion record only. Production verification
    must still validate the authoritative child report, data and source identities.
    """
    if not re.fullmatch("[a-f0-9]{32}", request) or not 0 < stall <= timeout <= 4500 or total < 1:
        raise ValueError("Invalid request or bounds")
    work = Path(directory) / request
    work.mkdir(mode=0o700, exist_ok=False)
    start = last = time.monotonic()
    state = dict(request=request, stage="startup", completed=0, expected=total,
                 reused=0, prepared=0, excluded=0, observed={}, tail=[], stages=(),
                 training_authorized=False, outcome="running", exit_code=None)
    marks = []
    seen = set()
    invalid = False
    pending = b""
    proc = None
    journal = Journal(work / "progress.json", writer)

    def emit(now):
        state.update(elapsed_s=now-start, last_progress_s=last-start, idle_s=now-last)
        state["download_Bps_elapsed"] = (state["observed"]["download"] / max(.001, now-start)
                                         if "download" in state["observed"] else None)
        journal.put({**state, "observed": dict(state["observed"]), "tail": list(state["tail"])})

    def consume(raw):
        nonlocal last, invalid
        line = raw.decode("utf8", "replace").strip()
        if match := RECORD.fullmatch(line):
            index, count, name, status = match.groups()
            token = hashlib.sha256((request + name).encode()).hexdigest()[:16]
            if int(count) != total or int(index) != len(seen)+1 or token in seen:
                invalid = True
                return
            seen.add(token)
            state.update(stage="recording_complete", completed=len(seen), recording=token)
            state[status] += 1
            event = f"{index}/{count} {status} {token}"
        elif match := TASK.fullmatch(line):
            if match[1] in state["stages"]:
                return
            state["stage"] = event = match[1]
            state["stages"] += (event,)
        elif match := STAGE.fullmatch(line):
            stage, value = match[1], int(match[2])
            if value <= state["observed"].get(stage, -1):
                return
            state["stage"] = stage
            state["observed"][stage] = value
            event = f"{stage} {value}"
        elif match := DONE.fullmatch(line):
            if len(marks) < 2:
                marks.append(match.groups())
            return
        else:
            if line.startswith(("DONE", "PROGRESS", "[")):
                invalid = True
            if match := ERROR.fullmatch(line):
                state["error"] = match[1]
            state["omitted"] = state.get("omitted", 0) + 1
            return
        state["tail"] = (state["tail"] + [event])[-12:]
        last = time.monotonic()

    try:
        state["free_bytes_at_start"] = shutil.disk_usage(work).free
        proc = subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True, env={**os.environ, "PROBE_REQUEST": request})
        emit(start)
        next_write = start
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                now = time.monotonic()
                left = min(start + timeout, last + stall) - now
                if left <= 0:
                    state["outcome"] = "timeout" if now >= start+timeout else "stalled"
                    break
                if now >= next_write:
                    emit(now)
                    next_write = now + min(2., stall / 3)
                if selector.select(min(left, .1)):
                    block = os.read(proc.stdout.fileno(), 8192)
                    if not block:
                        if pending:
                            consume(pending)
                            pending = b""
                        if proc.poll() is not None:
                            state["outcome"] = "exited"
                            break
                        time.sleep(min(.01, left))
                        continue
                    *lines, pending = (pending + block).split(b"\n")
                    for raw in lines:
                        consume(raw)
                    if len(pending) > 4096:
                        pending = b""
                        invalid = True
        if state["outcome"] == "exited":
            expected = {"synthetic": True, "request": request, "count": total}
            raw = json.dumps(expected, sort_keys=True).encode()
            result = work / "synthetic-result.json"
            valid = (not invalid and len(seen) == total and
                     marks == [(request, hashlib.sha256(raw).hexdigest())] and
                     not result.is_symlink() and result.is_file() and
                     result.stat().st_size == len(raw) and result.read_bytes() == raw)
            if proc.returncode:
                state["outcome"] = "interrupted" if proc.returncode < 0 else "failed"
            else:
                state["outcome"] = "synthetic_complete" if valid else "unverified"
    except OSError as exc:
        state.update(outcome="io_error", error=type(exc).__name__)
    finally:
        if proc is not None:
            if proc.poll() is None or state["outcome"] in ("timeout", "stalled"):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                state["exit_code"] = proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                state["outcome"] = "cleanup_unconfirmed"
            proc.stdout.close()
        emit(time.monotonic())
        journal.stop.set()
        journal.worker.join(timeout=.25)
        state["journal_confirmed"] = not (journal.failed or journal.worker.is_alive())
    return state
