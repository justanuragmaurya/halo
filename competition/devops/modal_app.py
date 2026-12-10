"""Modal batch jobs for ft-inkling (thinkingmachines/Inkling-2-Mini) Safe CLI / DevOps Remediation.

Uses Modal Volume v2 (`halo-runs`) and bounded batch GPU functions (scale-to-zero immediately).
Run from the root of the halo-private checkout:
  modal run competition/devops/modal_app.py::smoke_sft
  modal run competition/devops/modal_app.py::smoke_offline_grpo
  modal run competition/devops/modal_app.py::smoke_vllm
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "halo-ft-inkling-devops"
VOLUME_NAME = "halo-runs"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_NIGHTLY_URI = "vllm/vllm-openai:nightly"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Mount local competition/devops code into the stock Halo 1.3.0 image (no image rebuild).
halo_image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .add_local_dir("competition/devops", remote_path="/workspace/competition/devops")
)

vllm_image = (
    modal.Image.from_registry(VLLM_NIGHTLY_URI)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*",
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .add_local_dir("competition/devops", remote_path="/workspace/competition/devops")
)

SHARED_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONPATH": "/workspace",
}


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _config_with_dataset(base_yaml: str, dataset_path: str, tag: str) -> str:
    """Write a copy of base_yaml with `dataset` replaced (Halo refuses --dataset CLI overrides)."""
    import yaml

    cfg = yaml.safe_load(Path("/workspace", base_yaml).read_text(encoding="utf-8"))
    cfg["dataset"] = [dataset_path]
    out_path = Path("/mnt/halo/tmp") / f"{tag}.yaml"
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out_path)


def _run(cmd: list[str], *, cwd: str = "/workspace") -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


# ---------------------------------------------------------------------------
# Phase 1 Smoke Tests
# ---------------------------------------------------------------------------
@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3600,
)
def smoke_sft() -> None:
    """5-step LoRA SFT smoke test on 1x H200 using built-in gold trajectories."""
    _ensure_dirs()
    smoke_jsonl = "/mnt/halo/data/smoke_sft.jsonl"
    _run([
        "python", "competition/devops/generate_sft_data.py",
        "--gold_smoke", "--per_family", "10", "--output", smoke_jsonl,
    ])
    smoke_yaml = _config_with_dataset(
        "competition/devops/configs/sft_inkling2_mini.yaml", smoke_jsonl, "smoke_sft"
    )
    _run([
        "python", "scripts/training/sft.py",
        smoke_yaml,
        "--max_steps=5",
        "--gradient_accumulation_steps=2",
        "--eval_strategy=no",
        "--save_strategy=no",
        "--output_dir=/mnt/halo/checkpoints/smoke-sft",
        "--report_to=none",
    ])
    volume.commit()


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3600,
)
def smoke_offline_grpo() -> None:
    """10-step LoRA Offline GRPO smoke test on 1x H200."""
    _ensure_dirs()
    smoke_jsonl = "/mnt/halo/data/smoke_grpo.jsonl"
    _run([
        "python", "competition/devops/score_rollouts.py",
        "--smoke", "--per_family", "8", "--output", smoke_jsonl,
    ])
    smoke_yaml = _config_with_dataset(
        "competition/devops/configs/offline_grpo_inkling2_mini.yaml", smoke_jsonl, "smoke_grpo"
    )
    _run([
        "python", "scripts/training/grpo/offline.py",
        smoke_yaml,
        "--max_steps=10",
        "--gradient_accumulation_steps=2",
        "--eval_strategy=no",
        "--save_strategy=no",
        "--output_dir=/mnt/halo/checkpoints/smoke-grpo",
        "--report_to=none",
    ])
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3600,
)
def smoke_vllm(model: str = "thinkingmachines/Inkling-2-Mini", pilot_per_family: int = 0) -> None:
    """Smoke-test vLLM nightly serving Inkling-2-Mini, and optionally run the calibration pilot."""
    _ensure_dirs()
    server = subprocess.Popen(
        [
            "vllm", "serve", model,
            "--tensor-parallel-size", "1",
            "--max-model-len", "16384",
            "--reasoning-parser", "inkling",
            "--port", "8000",
        ],
        cwd="/workspace",
    )
    try:
        # Wait for health endpoint (fail fast if vLLM exits early)
        deadline = time.time() + 600
        while time.time() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {server.returncode}")
            try:
                with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError("vLLM server failed to become healthy within 600s")

        print("vLLM server healthy!", flush=True)
        if pilot_per_family > 0:
            _run([
                "python", "competition/devops/eval.py",
                "--model", model,
                "--backend", "vllm",
                "--api_base", "http://localhost:8000/v1",
                "--split", "pilot",
                "--per_family", str(pilot_per_family),
                "--batch_size", "8",
                "--output_dir", "/mnt/halo/evals/pilot_base",
            ])
            volume.commit()
    finally:
        server.terminate()
        server.wait(timeout=30)


# ---------------------------------------------------------------------------
# Full Training, Merging & Official Eval Jobs
# ---------------------------------------------------------------------------
@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=4 * 3600,
)
def train_sft(dataset_path: str = "/mnt/halo/data/sft_train.jsonl", output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-devops-sft") -> None:
    _ensure_dirs()
    cfg_yaml = _config_with_dataset(
        "competition/devops/configs/sft_inkling2_mini.yaml", dataset_path, "train_sft"
    )
    _run([
        "python", "scripts/training/sft.py",
        cfg_yaml,
        f"--output_dir={output_dir}",
        "--report_to=none",
    ])
    volume.commit()


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3600,
)
def merge_lora(adapter_dir: str, output_dir: str) -> None:
    _ensure_dirs()
    _run([
        "python", "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", adapter_dir,
        "--output_dir", output_dir,
    ])
    volume.commit()


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=4 * 3600,
)
def train_offline_grpo(
    model_path: str,
    dataset_path: str,
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-devops-grpo-r1",
) -> None:
    _ensure_dirs()
    cfg_yaml = _config_with_dataset(
        "competition/devops/configs/offline_grpo_inkling2_mini.yaml", dataset_path, "train_offline_grpo"
    )
    _run([
        "python", "scripts/training/grpo/offline.py",
        cfg_yaml,
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ])
    volume.commit()


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=4 * 3600,
)
def run_official_hf_eval(
    model_path: str = "thinkingmachines/Inkling-2-Mini",
    adapter_path: str = "",
    seed: int = 42,
    per_family: int = 20,
    output_dir: str = "/mnt/halo/evals/official_run",
) -> None:
    _ensure_dirs()
    cmd = [
        "python", "competition/devops/eval.py",
        "--model", model_path,
        "--backend", "hf",
        "--split", "eval",
        "--per_family", str(per_family),
        "--seed", str(seed),
        "--batch_size", "4",
        "--output_dir", output_dir,
    ]
    if adapter_path:
        cmd.extend(["--adapter", adapter_path])
    _run(cmd)
    volume.commit()
