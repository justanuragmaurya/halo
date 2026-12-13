"""Modal batch GPU jobs for ft-inkling (thinkingmachines/Inkling-2-Mini) EnterpriseOps + Multi-Constraint.

Reuses the cached Modal Volume v2 (`halo-runs`) and stock Halo 1.3.0 / vLLM nightly image layers.
All jobs are bounded batch runs that scale to zero immediately on exit.

Examples (run from repo root with MODAL_IMAGE_BUILDER_VERSION=2025.06):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::pilot_base
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::train_sft
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::merge_lora --adapter-dir ... --output-dir ...
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::sample_rollouts --model-path ...
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::train_offline_grpo --model-path ... --dataset-path ...
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/enterprise_ops/modal_app.py::run_official_hf_eval --model-path ...
"""

from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "halo-ft-inkling-entops"
VOLUME_NAME = "halo-runs"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_NIGHTLY_URI = "vllm/vllm-openai:nightly"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Keep identical base layers to reuse Modal's image cache cleanly.
halo_image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .add_local_dir("competition/enterprise_ops", remote_path="/workspace/competition/enterprise_ops")
)

vllm_image = (
    modal.Image.from_registry(VLLM_NIGHTLY_URI)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*",
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .add_local_dir("competition/enterprise_ops", remote_path="/workspace/competition/enterprise_ops")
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
    """Write a temp YAML with `dataset` replaced (Halo refuses --dataset CLI overrides)."""
    import yaml

    cfg = yaml.safe_load(Path("/workspace", base_yaml).read_text(encoding="utf-8"))
    cfg["dataset"] = [dataset_path]
    out_path = Path("/mnt/halo/tmp") / f"{tag}.yaml"
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out_path)


def _run(cmd: list[str], *, cwd: str = "/workspace") -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _start_vllm_server(model: str) -> subprocess.Popen:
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
    deadline = time.time() + 600
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {server.returncode}")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as r:
                if r.status == 200:
                    print("vLLM server healthy!", flush=True)
                    return server
        except Exception:
            time.sleep(5)
    server.terminate()
    raise RuntimeError("vLLM server failed to become healthy within 600s")


# ---------------------------------------------------------------------------
# Fast vLLM Calibration Pilot (train domains only — NEVER peeks at eval split)
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3600,
)
def pilot_base(
    model: str = "thinkingmachines/Inkling-2-Mini",
    split: str = "pilot",
    per_domain: int = 10,
    seed: int = 42,
    tag: str = "entops_pilot_base",
    run_ifbench: bool = False,
) -> None:
    """Run fair multi-turn evaluation (max_turns=8 + dual-format tool parser) via vLLM on 1x H200."""
    _ensure_dirs()
    server = _start_vllm_server(model)
    try:
        _run([
            "python", "competition/enterprise_ops/eval.py",
            "--model", model,
            "--backend", "vllm",
            "--api_base", "http://localhost:8000/v1",
            "--split", split,
            "--per_domain", str(per_domain),
            "--seed", str(seed),
            "--max_tokens", "1024",
            "--temperature", "0.0",
            "--reasoning_effort", "low",
            "--batch_size", "8",
            "--output_dir", f"/mnt/halo/evals/{tag}",
        ])
        if run_ifbench:
            _run([
                "python", "competition/enterprise_ops/eval_ifbench.py",
                "--model", model,
                "--api_base", "http://localhost:8000/v1",
                "--prompts_jsonl", "/mnt/halo/evals/ifbench_base/preds.jsonl",
                "--max_tokens", "2048",
                "--temperature", "0.0",
                "--reasoning_effort", "low",
                "--concurrency", "16",
                "--output", f"/mnt/halo/evals/{tag}_ifbench/preds.jsonl",
            ])
        volume.commit()
    finally:
        server.terminate()
        server.wait(timeout=30)


# ---------------------------------------------------------------------------
# Stage 1: LoRA SFT + Adapter Merge
# ---------------------------------------------------------------------------
@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=4 * 3600,
)
def train_sft(
    dataset_path: str = "/mnt/halo/data/entops_sft_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-entops-sft",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-4,
    gradient_accumulation_steps: int = 16,
    warmup_steps: int = 10,
    save_strategy: str = "steps",
    eval_strategy: str = "steps",
    merge_output_dir: str = "",
) -> None:
    _ensure_dirs()
    cfg_yaml = _config_with_dataset(
        "competition/enterprise_ops/configs/sft_inkling2_mini.yaml", dataset_path, "entops_train_sft"
    )
    _run([
        "python", "scripts/training/sft.py",
        cfg_yaml,
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        f"--gradient_accumulation_steps={gradient_accumulation_steps}",
        f"--warmup_steps={warmup_steps}",
        f"--save_strategy={save_strategy}",
        f"--eval_strategy={eval_strategy}",
        "--report_to=none",
    ])
    if merge_output_dir:
        out = Path(output_dir)
        adapter_dir = out
        if not (out / "adapter_model.safetensors").exists():
            ckpts = sorted(
                (p for p in out.glob("checkpoint-*") if p.is_dir()),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            )
            if not ckpts:
                raise RuntimeError(f"No checkpoint-* or adapter_model.safetensors found in {output_dir}")
            adapter_dir = ckpts[-1]
        print(f"Streaming-merging adapter from {adapter_dir} -> {merge_output_dir}", flush=True)
        _run([
            "python", "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", str(adapter_dir),
            "--output_dir", merge_output_dir,
            "--streaming",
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
def merge_lora(adapter_dir: str, output_dir: str, streaming: bool = True) -> None:
    _ensure_dirs()
    cmd = [
        "python", "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", adapter_dir,
        "--output_dir", output_dir,
    ]
    if streaming:
        cmd.append("--streaming")
    _run(cmd)
    volume.commit()


# ---------------------------------------------------------------------------
# Stage 2: On-Policy Rollout Sampling + Offline GRPO
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=SHARED_ENV,
    timeout=3 * 3600,
)
def sample_rollouts(
    model_path: str,
    output_path: str = "/mnt/halo/data/entops_grpo_r1.jsonl",
    if_prompts_path: str = "",
    per_domain: int = 20,
    k: int = 6,
    base_seed: int = 50_000,
    temperature: float = 0.8,
) -> None:
    _ensure_dirs()
    server = _start_vllm_server(model_path)
    try:
        cmd = [
            "python", "competition/enterprise_ops/score_rollouts.py",
            "--model", model_path,
            "--api_base", "http://localhost:8000/v1",
            "--per_domain", str(per_domain),
            "--k", str(k),
            "--base_seed", str(base_seed),
            "--temperature", str(temperature),
            "--output", output_path,
        ]
        if if_prompts_path:
            cmd.extend(["--if_prompts_jsonl", if_prompts_path])
        _run(cmd)
        volume.commit()
    finally:
        server.terminate()
        server.wait(timeout=30)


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
    dataset_path: str = "/mnt/halo/data/entops_grpo_r1.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-entops-grpo-r1",
    learning_rate: float = 5.0e-6,
    kl_beta: float = 0.05,
    gradient_accumulation_steps: int = 8,
    num_train_epochs: float = 1.0,
    merge_output_dir: str = "",
) -> None:
    _ensure_dirs()
    cfg_yaml = _config_with_dataset(
        "competition/enterprise_ops/configs/offline_grpo_inkling2_mini.yaml", dataset_path, "entops_train_grpo"
    )
    _run([
        "python", "scripts/training/grpo/offline.py",
        cfg_yaml,
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--learning_rate={learning_rate}",
        f"--kl_beta={kl_beta}",
        f"--gradient_accumulation_steps={gradient_accumulation_steps}",
        f"--num_train_epochs={num_train_epochs}",
        "--report_to=none",
    ])
    if merge_output_dir:
        out = Path(output_dir)
        adapter_dir = out
        if not (out / "adapter_model.safetensors").exists():
            ckpts = sorted(
                (p for p in out.glob("checkpoint-*") if p.is_dir()),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            )
            if not ckpts:
                raise RuntimeError(f"No checkpoint-* or adapter_model.safetensors found in {output_dir}")
            adapter_dir = ckpts[-1]
        print(f"Streaming-merging Offline GRPO adapter from {adapter_dir} -> {merge_output_dir}", flush=True)
        _run([
            "python", "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", str(adapter_dir),
            "--output_dir", merge_output_dir,
            "--streaming",
        ])
    volume.commit()


# ---------------------------------------------------------------------------
# Official Stock-Halo Offline Evaluation (3 seeds on disjoint eval domains)
# ---------------------------------------------------------------------------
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
    per_domain: int = 10,
    batch_size: int = 16,
    output_dir: str = "/mnt/halo/evals/entops_official",
) -> None:
    _ensure_dirs()
    cmd = [
        "python", "competition/enterprise_ops/eval.py",
        "--model", model_path,
        "--backend", "hf",
        "--split", "eval",
        "--per_domain", str(per_domain),
        "--seed", str(seed),
        "--batch_size", str(batch_size),
        "--output_dir", output_dir,
    ]
    if adapter_path:
        cmd.extend(["--adapter", adapter_path])
    _run(cmd)
    volume.commit()
