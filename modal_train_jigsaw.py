"""Modal training for the jigsaw reassembly model.

Two functions:
  build_dataset   — generate N jigsaw samples into shards on a persistent volume
                    (one-time; subsequent trainings reuse the shards).
  train           — run train_adjacency.py (or train_jigsaw.py) against the
                    sharded dataset on volume.

Volume layout (`jigsaw-data`):
  /vol/jigsaw_1m/shard_000.npz ... shard_009.npz
  /vol/checkpoints/jigsaw/...
  /vol/logs/jigsaw/

Usage:
  # One-time dataset generation on Modal
  modal run modal_train_jigsaw.py::build_dataset --n 1_000_000 --shards 10

  # Train adjacency pretraining
  modal run modal_train_jigsaw.py --task adj --steps 10000

  # Train pose task
  modal run modal_train_jigsaw.py --task pose --steps 20000 \
      --init-ckpt /vol/checkpoints/jigsaw/adj/ckpt_stepXXXX.pt
"""

import os

import modal

app = modal.App("jigsaw-reassembly")
_HERE = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=2.0,<3",
        "scipy",
        "shapely>=2.0",
        "tqdm",
        "torch==2.5.1",
        "matplotlib",
    )
    .add_local_dir(os.path.join(_HERE, "src"), remote_path="/root/project/src")
    .add_local_dir(os.path.join(_HERE, "scripts"), remote_path="/root/project/scripts")
)

volume = modal.Volume.from_name("jigsaw-data", create_if_missing=True)


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=3600,
    volumes={"/vol": volume},
)
def build_dataset(
    n: int = 1_000_000,
    shards: int = 10,
    workers: int = 12,
    seed: int = 0,
    out_dir: str = "/vol/jigsaw_1m",
):
    import subprocess
    import sys
    import time

    sys.path.insert(0, "/root/project")
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        "python", "-u", "-m", "scripts.build_jigsaw_dataset",
        "--n", str(n),
        "--shards", str(shards),
        "--workers", str(workers),
        "--seed", str(seed),
        "--out-dir", out_dir,
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd="/root/project")
    elapsed = time.time() - t0
    print(f"build_dataset exit={proc.returncode}  wall={elapsed:.1f}s", flush=True)
    volume.commit()
    return {"exit": proc.returncode, "wall_seconds": elapsed, "out_dir": out_dir}


def _build_train_cmd(
    task: str,
    steps: int,
    batch: int,
    lr: float,
    warmup: int,
    log_every: int,
    val_every: int,
    ckpt_every: int,
    workers: int,
    d_model: int,
    heads: int,
    layers_piece: int,
    layers_cross: int,
    pool: str,
    n_registers: int,
    k_max: int,
    temperature: float,
    no_anchor: bool,
    init_ckpt: str,
    ckpt_dir: str,
    shard_dir: str,
):
    if task == "adj":
        module = "scripts.train_adjacency"
    elif task == "pose":
        module = "scripts.train_jigsaw"
    elif task == "next":
        module = "scripts.train_next_piece"
    elif task == "place":
        module = "scripts.train_placement"
    else:
        raise ValueError(f"unknown task={task!r} (expected 'adj' | 'pose' | 'next' | 'place')")

    cmd = [
        "python", "-u", "-m", module,
        "--shard-dir", shard_dir,
        "--steps", str(steps),
        "--batch", str(batch),
        "--lr", str(lr),
        "--warmup", str(warmup),
        "--log-every", str(log_every),
        "--val-every", str(val_every),
        "--ckpt-every", str(ckpt_every),
        "--num-workers", str(workers),
        "--ckpt-dir", ckpt_dir,
    ]
    if task == "place":
        # Dedicated correspondence model; no pretrained trunk.
        cmd += [
            "--d-model", str(d_model),
            "--heads", str(heads),
            "--layers", str(layers_cross),    # reuse layers_cross arg for block count
            "--temperature", str(temperature),
        ]
        return cmd
    cmd += [
        "--d-model", str(d_model),
        "--heads", str(heads),
        "--layers-piece", str(layers_piece),
        "--layers-cross", str(layers_cross),
        "--pool", pool,
    ]
    if task == "adj":
        cmd += [
            "--n-registers", str(n_registers),
            "--k-max", str(k_max),
            "--temperature", str(temperature),
        ]
        if no_anchor:
            cmd.append("--no-anchor")
    elif task == "next":
        cmd += [
            "--n-registers", str(n_registers),
            "--k-max", str(k_max),
        ]
    if init_ckpt:
        cmd += ["--init-ckpt", init_ckpt]
    return cmd


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=28800,
    volumes={"/vol": volume},
)
def train(
    task: str = "adj",
    steps: int = 10000,
    batch: int = 256,
    lr: float = 3e-4,
    warmup: int = 500,
    log_every: int = 100,
    val_every: int = 500,
    ckpt_every: int = 1000,
    workers: int = 2,
    d_model: int = 128,
    heads: int = 8,
    layers_piece: int = 3,
    layers_cross: int = 6,
    pool: str = "attn",
    n_registers: int = 0,
    k_max: int = 7,
    temperature: float = 0.1,
    no_anchor: bool = True,
    init_ckpt: str = "",
    ckpt_subdir: str = "",
    shard_dir: str = "/vol/jigsaw_1m",
):
    import subprocess
    import sys
    import time

    sys.path.insert(0, "/root/project")

    import torch
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    print(f"torch {torch.__version__}  CUDA {torch.version.cuda}", flush=True)
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM: {total/1e9:.1f} GB total, {free/1e9:.1f} GB free", flush=True)

    # Pick up any shards written by a previous build_dataset run.
    volume.reload()
    if os.path.isdir(shard_dir):
        n_shards = len([f for f in os.listdir(shard_dir) if f.endswith('.npz')])
        print(f"Dataset: {shard_dir}  ({n_shards} shards)", flush=True)
    else:
        print(f"WARNING: {shard_dir} does not exist on the volume", flush=True)

    if not ckpt_subdir:
        ckpt_subdir = task + ("_na" if no_anchor else "")
    ckpt_dir = f"/vol/checkpoints/jigsaw/{ckpt_subdir}"
    os.makedirs(ckpt_dir, exist_ok=True)

    cmd = _build_train_cmd(
        task=task, steps=steps, batch=batch, lr=lr, warmup=warmup,
        log_every=log_every, val_every=val_every, ckpt_every=ckpt_every,
        workers=workers, d_model=d_model, heads=heads,
        layers_piece=layers_piece, layers_cross=layers_cross, pool=pool,
        n_registers=n_registers, k_max=k_max, temperature=temperature,
        no_anchor=no_anchor, init_ckpt=init_ckpt,
        ckpt_dir=ckpt_dir, shard_dir=shard_dir,
    )
    print("Launching:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd="/root/project")
    elapsed = time.time() - t0
    print(f"Training exit: {proc.returncode}  wall={elapsed:.1f}s "
          f"({elapsed/60:.1f} min)", flush=True)
    volume.commit()
    return {"exit": proc.returncode, "wall_seconds": elapsed,
            "ckpt_dir": ckpt_dir}


@app.function(image=image, volumes={"/vol": volume}, timeout=600)
def list_vol(path: str = "/vol"):
    """Debug helper: list contents of the volume."""
    out = []
    for root, dirs, files in os.walk(path):
        rel = os.path.relpath(root, path)
        for f in files:
            full = os.path.join(root, f)
            try:
                size = os.path.getsize(full) / 1e6
            except OSError:
                size = -1
            out.append(f"  {os.path.join(rel, f)}  {size:.1f} MB")
    for line in out[:200]:
        print(line, flush=True)
    return len(out)


@app.local_entrypoint()
def main(
    task: str = "adj",
    steps: int = 10000,
    batch: int = 256,
    lr: float = 3e-4,
    no_anchor: bool = True,
    d_model: int = 128,
    heads: int = 8,
    layers_piece: int = 3,
    layers_cross: int = 6,
    pool: str = "attn",
    n_registers: int = 0,
    k_max: int = 7,
    temperature: float = 0.1,
    init_ckpt: str = "",
    ckpt_subdir: str = "",
    shard_dir: str = "/vol/jigsaw_1m",
):
    result = train.remote(
        task=task, steps=steps, batch=batch, lr=lr,
        no_anchor=no_anchor,
        d_model=d_model, heads=heads,
        layers_piece=layers_piece, layers_cross=layers_cross, pool=pool,
        n_registers=n_registers, k_max=k_max, temperature=temperature,
        init_ckpt=init_ckpt,
        ckpt_subdir=ckpt_subdir,
        shard_dir=shard_dir,
    )
    print(result)
