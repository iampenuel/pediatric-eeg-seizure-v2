"""Bounded shape and restore tests on generated tensors, never EEG."""
import argparse
import hashlib
import importlib.resources
import json
import os
import random
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from seizure_v2.common import sha256
from seizure_v2.models import make_model
from .environment import cuda_issues, inspect_host, memory

NETWORK_SHA = "c2be8db8e008cee995417858b528a681fc1c14afc52894f59888ff2684a60243"


def finite(tensor):
    if not torch.isfinite(tensor).all().item():
        raise ValueError("Non-finite synthetic result")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


def rng(device):
    state = {"cpu": torch.get_rng_state(), "python": random.getstate(),
             "numpy": np.random.get_state()[1].tolist(),
             "numpy_position": np.random.get_state()[2:]}
    if device != "cpu":
        state[device] = getattr(torch, device).get_rng_state().cpu()
    return state


def restore(state, device):
    random.setstate(state["python"])
    np.random.set_state(("MT19937", np.asarray(state["numpy"], dtype=np.uint32),
                         *state["numpy_position"]))
    torch.set_rng_state(state["cpu"])
    if device != "cpu":
        getattr(torch, device).set_rng_state(state[device])
    current = rng(device)
    for k, value in state.items():
        if not (torch.equal(value, current[k]) if torch.is_tensor(value) else value == current[k]):
            raise ValueError("RNG readback differs")


def measure(model_name, device="cpu", batch=2, steps=3, *, scratch=None, keep=None):
    """Use only disposable synthetic tensors. Times include synchronous safety checks."""
    if device not in ("cpu", "mps", "cuda") or batch not in (2, 4, 8, 16, 32, 64, 128) or not 1 <= steps <= 10:
        raise ValueError("Unsupported synthetic benchmark settings")
    if device != "cuda" and batch > 8:
        raise ValueError("Local smoke tests are limited to eight samples")
    if device == "cuda" and cuda_issues(inspect_host(scratch)):
        raise ValueError("CUDA preflight failed")
    if device == "mps" and (not torch.backends.mps.is_available()
                            or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"):
        raise RuntimeError("Native MPS required with fallback disabled")
    if keep is not None and Path(keep).exists():
        raise FileExistsError("Refusing to replace an existing synthetic checkpoint")
    start = memory()
    samples = [start]

    def guard():
        now = memory()
        samples.append(now)
        if (now["pressure"] in (4, 8) or now["available_mib"] < 512
                or now["swap_mib"] - start["swap_mib"] > 192
                or (now["pressure"] == 2 and batch > 2)):
            raise MemoryError("Local memory guard stopped this synthetic trial")

    guard()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x = torch.randn(batch, 18, 2048, dtype=torch.float32, device=device)
    y = (torch.arange(batch, device=device) % 2).float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=x.new_tensor(2.0))
    sync(device)
    began = perf_counter()
    model = make_model(model_name).to(device)
    source = importlib.resources.files("seizure_v2.models").joinpath("networks.py")
    if (type(model).__module__ != "seizure_v2.models.networks"
            or hashlib.sha256(source.read_bytes()).hexdigest() != NETWORK_SHA):
        raise ValueError("Unexpected model implementation")
    if any(p.device != x.device or p.dtype != x.dtype for p in model.parameters()):
        raise ValueError("Unexpected placement or dtype")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    sync(device)
    initialization = perf_counter() - began

    def step():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if logits.shape != y.shape or logits.device != x.device:
            raise ValueError("Wrong output")
        loss = criterion(logits, y)
        finite(loss)
        finite(logits)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        if any(g is None or g.device != x.device for g in grads):
            raise ValueError("Missing gradient or wrong device")
        norm = torch.stack([g.norm() for g in grads]).norm()
        finite(norm)
        if norm.item() == 0:
            raise ValueError("All gradients vanished")
        optimizer.step()
        sync(device)
        return loss.item()

    def timed(fn):
        sync(device)
        start_time = perf_counter()
        value = fn()
        sync(device)
        return perf_counter() - start_time, value

    initial = next(model.parameters()).detach().clone()
    step()  # untimed warm-up
    if torch.equal(initial, next(model.parameters())):
        raise ValueError("Adam made no update")
    times, history = [], []
    for _ in range(steps):
        guard()
        elapsed, loss = timed(step)
        times.append(elapsed)
        history.append(loss)
    for p in model.parameters():
        finite(p)
    model.eval()
    with torch.inference_mode():
        expected = model(x)
        finite(expected)
        inference = [timed(lambda: model(x))[0] for _ in range(steps)]
    guard()
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        path = Path(directory) / "fixture.pt"
        torch.save(dict(purpose="synthetic-only", architecture=model_name, model=model.state_dict(),
                        adam=optimizer.state_dict(), history=history, rng=rng(device), backend=device,
                        normalization={"mean": torch.zeros(18), "std": torch.ones(18)}), path)
        digest = sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = make_model(model_name).to(device)
        model.load_state_dict(state["model"], strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.load_state_dict(state["adam"])
        if len(optimizer.state) != len(list(model.parameters())) or state["history"] != history:
            raise ValueError("Incomplete optimizer or history")
        model.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(x), expected)
        restore(state["rng"], device)
        first = next(model.parameters())
        before = first.detach().clone()
        n = optimizer.state[first]["step"].item()
        step()
        if optimizer.state[first]["step"].item() != n + 1 or torch.equal(first, before):
            raise ValueError("Restored optimizer did not advance")
        if keep is not None:
            with Path(keep).open("xb") as out:
                out.write(path.read_bytes())
            if sha256(keep) != digest:
                raise ValueError("Synthetic export changed")
    guard()
    result = dict(kind="synthetic-only", architecture=type(model).__name__, device=str(x.device),
                  total=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  input=list(x.shape), output=list(expected.shape), dtype=str(x.dtype),
                  init_s=initialization, batch=batch, warmup=1, steps_s=times, inference_s=inference,
                  median_s=statistics.median(times), stdev_s=statistics.pstdev(times),
                  samples_s=batch/statistics.median(times),
                  inference_samples_s=batch/statistics.median(inference),
                  checkpoint_sha256=digest, restored=True, memory=samples)
    if device == "mps":
        result.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory())
    if device == "cuda":
        result["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
    if sys.platform == "darwin":
        import resource
        result["process_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["baseline", "residual"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(measure(args.model, args.device, args.batch, args.steps), allow_nan=False))
