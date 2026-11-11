"""Persist the model, optimizer and rollout state at a completed logging boundary."""

import platform
from importlib.metadata import version

import csv
import json
import os

import torch


def configure(folder, args, kind):
    config = {key: value for key, value in vars(args).items() if key != "resume"}
    config.update(kind=kind, torch_version=str(torch.__version__))
    config["environment"] = {
        "python": platform.python_version(),
        "torchvision": version("torchvision"),
        "numpy": version("numpy"),
        "pillow": version("Pillow"),
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
    }
    path = folder / "config.json"
    if args.resume:
        if not (folder / "training.pt").is_file():
            raise ValueError("Resuming requires a training checkpoint from this version.")
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume with the same training arguments and environment.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def atomic_save(value, path):
    temporary = path.with_suffix(".pending")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_training(folder, model, optimizer, scheduler, rng, pool, iteration, averages, elapsed):
    weights = model.state_dict()
    device = next(model.parameters()).device
    state = dict(
        iteration=iteration,
        elapsed=elapsed,
        averages=averages,
        model=weights,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        python_rng=rng.getstate(),
        cpu_rng=torch.get_rng_state(),
        device_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        pool={key: getattr(pool, key) for key in ("image", "mask", "state", "age")} if pool else {},
    )
    atomic_save(state, folder / "training.pt")
    atomic_save(weights, folder / "model.pt")


def restore(folder, model, optimizer, scheduler, rng, pool):
    state = torch.load(folder / "training.pt", map_location="cpu", weights_only=True)
    device = next(model.parameters()).device
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    for key, value in state["pool"].items():
        setattr(pool, key, value.to(device))
    rng.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if state["device_rng"] is not None:
        torch.cuda.set_rng_state(state["device_rng"], device)
    atomic_save(state["model"], folder / "model.pt")
    return state["iteration"], *state["averages"], state["elapsed"]


def open_log(path, resume, iteration):
    if resume:
        with path.open(encoding="utf-8", newline="") as source:
            rows = csv.reader(source)
            header = next(rows)
            complete = [row for row in rows if row and row[0].isdigit() and int(row[0]) <= iteration]
        temporary = path.with_suffix(".pending")
        with temporary.open("w", encoding="utf-8", newline="") as target:
            csv.writer(target).writerows([header, *complete])
        os.replace(temporary, path)
    return path.open("a" if resume else "x", encoding="utf-8", newline="")
