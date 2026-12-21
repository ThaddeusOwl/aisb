"""Per-section settings for the Colab notebooks built by `build_notebooks.py`.

Each entry says what a section needs on Google Colab:

- `runtime`: "cpu", "T4" (the free Colab GPU, 15 GB), "L4" (Colab Pro, 22 GB)
  or "A100" (Colab Pro, 40 GB). GPU
  runtimes are written into the notebook metadata, so Colab offers the right
  accelerator when the notebook is opened.
- `pip`: packages to install on top of Colab's preinstalled stack. Colab already
  ships torch, numpy, pandas, matplotlib, scipy, scikit-learn, requests, tqdm and
  pillow; do not pin those here, because reinstalling torch or numpy forces a
  runtime restart. Other pins follow the repository's requirements.txt (e.g.
  transformers < 5, which the exercises depend on).
- `secrets`: Colab secrets (key icon in the left sidebar) the section reads.
  They are written to the repository-root `.env`, where `aisb_utils.env` and
  the 6.2 utilities look for them.
- `colab`: False for sections that cannot run on Colab at all (they need Docker,
  lab hardware, or a deliberately vulnerable host). Their notebooks are still
  built for reading and local use, but the index marks them as local-only.
- `note`: shown in the notebook's Colab banner and in the notebook index.
"""

from dataclasses import dataclass, field

# Installed in every Colab notebook: used by aisb_utils (report, env loading).
BASE_PIP = ["termcolor~=3.1.0", "python-dotenv"]

TRANSFORMERS = ["transformers==4.57.6", "accelerate==1.10.1", "sentencepiece", "protobuf"]


@dataclass(frozen=True)
class ColabSection:
    runtime: str = "cpu"
    pip: list[str] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)
    colab: bool = True
    note: str = ""


OPENROUTER = ["OPENROUTER_API_KEY"]

SECTIONS: dict[str, ColabSection] = {
    "day0-setup": ColabSection(
        colab=False,
        note="Checks a local VS Code / Git setup for the in-person bootcamp. Not needed on Colab.",
    ),
    # --- Day 1: LLM internals (API-based, CPU) ---
    "1.1-llm-internals": ColabSection(pip=["openai", *TRANSFORMERS], secrets=OPENROUTER),
    "1.2-logprobs": ColabSection(pip=["openai"], secrets=OPENROUTER),
    "1.3-instruction-hierarchies": ColabSection(pip=["openai"], secrets=OPENROUTER),
    "1.4-prompt-injection": ColabSection(pip=["openai"], secrets=OPENROUTER),
    "1.5-rand-report": ColabSection(),
    # --- Day 2: coding agents and AI control ---
    "2.1-coding-agents": ColabSection(),
    "2.2-monitoring": ColabSection(
        colab=False,
        note="Runs ControlArena tasks in Docker sandboxes, which Colab cannot provide. "
        "Use a Linux machine with Docker (see the README's self-study table).",
    ),
    "2.3-control-protocols": ColabSection(
        colab=False,
        note="Runs ControlArena tasks in Docker sandboxes, which Colab cannot provide. "
        "Use a Linux machine with Docker (see the README's self-study table).",
    ),
    "2.4-safety-simulator": ColabSection(),
    # --- Day 3: LLM inference security (GPU) ---
    "3.1-tokenization": ColabSection(runtime="T4", pip=TRANSFORMERS),
    "3.2-jailbreaking": ColabSection(),
    "3.3-guardrails": ColabSection(
        runtime="L4",
        pip=TRANSFORMERS,
        note="Runs Qwen3-4B as both the chat model and its guard classifiers. Tested on an L4 "
        "(Colab Pro); the bootcamp setup assumes 24 GB, so the free T4 (15 GB) is untested.",
    ),
    "3.4-knowledge-distillation": ColabSection(runtime="T4", pip=TRANSFORMERS),
    "3.5-weight-extraction": ColabSection(runtime="T4", pip=TRANSFORMERS),
    # --- Day 4: training and data security (GPU) ---
    "4.1-model-editing": ColabSection(),
    "4.2-backdooring": ColabSection(
        runtime="T4", pip=[*TRANSFORMERS, "datasets==3.6.0", "peft==0.13.2"]
    ),
    "4.3-undoing-safety-finetuning": ColabSection(
        runtime="L4",
        pip=[*TRANSFORMERS, "jaxtyping", "inspect-ai==0.3.244", "agent-client-protocol<1.0"],
        note="Everything up to the optional MMLU benchmark runs on a free T4; the benchmark loads "
        "a second copy of the model and runs out of memory there, so use an L4 or A100 for it.",
    ),
    "4.4-safety-finetuning": ColabSection(
        runtime="A100",
        # datasets 4.x: datasets 3.6 imports torchvision's VideoReader, which the torchvision
        # pulled in by vLLM no longer has. vllm 0.23 is the newest release that accepts
        # transformers 4.57 (the repo pins vllm 0.6.3, which has no Python 3.13 wheels).
        pip=[*TRANSFORMERS, "datasets==4.8.5", "peft==0.13.2", "vllm==0.23.0"],
        secrets=["HF_TOKEN"],
        note="Optional section. Needs an HF_TOKEN with access to meta-llama/Llama-2-7b-chat-hf. "
        "Colab installs vLLM 0.23 here rather than the 0.6.3 the repo pins for local machines, "
        "because Colab runs Python 3.13.",
    ),
    # --- Day 5: adversarial ML (GPU) ---
    "5.1-adversarial-vision": ColabSection(runtime="T4", pip=TRANSFORMERS),
    "5.2-adversarial-language": ColabSection(runtime="T4", pip=TRANSFORMERS),
    "5.3-prefix-tuning": ColabSection(runtime="T4", pip=TRANSFORMERS),
    "5.4-watermarking": ColabSection(
        runtime="T4", pip=[*TRANSFORMERS, "diffusers==0.31.0", "jaxtyping"]
    ),
    # --- Day 6: infrastructure security ---
    "6.1-side-channel-monitoring": ColabSection(
        colab=False,
        note="Captures power traces with an oscilloscope attached to the bootcamp's GPU "
        "server. Browse the pre-captured traces linked in the README instead.",
    ),
    "6.2-swarm-analysis": ColabSection(secrets=OPENROUTER),
    # --- Day 7: infrastructure security and threat modelling ---
    "7.1-threat-modeling": ColabSection(),
    "7.2-nvidia-container-toolkit": ColabSection(
        colab=False,
        note="Exploits a vulnerable NVIDIA Container Toolkit on a disposable GPU host with "
        "Docker; Colab cannot provide one. The notebook is for reading only.",
    ),
    "7.3-gpu-rowhammer": ColabSection(),
}


# Where each section's solutions notebook was last run end to end, and how it
# went. Shown in COLAB.md so instructors know what has been checked. "Local CPU"
# means `aisb_utils/test_notebooks.py` on a laptop with Colab's package versions;
# "Colab <GPU>" means Run all in Google Colab itself.
TESTED_ON = "2026-12-21"
TESTED: dict[str, str] = {
    "1.1-llm-internals": "Local CPU: passes",
    "1.2-logprobs": "Colab CPU and local CPU: pass",
    "1.3-instruction-hierarchies": "Local CPU: passes",
    "1.4-prompt-injection": "Local CPU: passes",
    "1.5-rand-report": "Local CPU: passes (setup only; prose section)",
    "2.1-coding-agents": "Local CPU: passes (setup only; prose section)",
    "2.4-safety-simulator": "Local CPU: passes (setup only; prose section)",
    "3.1-tokenization": "Local CPU: passes",
    "3.2-jailbreaking": "Local CPU: passes (setup only; prose section)",
    "3.3-guardrails": "Colab L4: passes",
    "3.4-knowledge-distillation": "Colab T4: passes",
    "3.5-weight-extraction": "Colab T4: passes (on CPU, hidden-dimension detection fails)",
    "4.1-model-editing": "Local CPU: passes (setup only; overview section)",
    "4.2-backdooring": "Colab T4: passes",
    "4.3-undoing-safety-finetuning": "Colab L4: passes (T4: all but the MMLU benchmark)",
    "4.4-safety-finetuning": "Colab L4: fails at training (torchvision / vLLM conflict)",
    "5.1-adversarial-vision": "Local CPU: passes",
    "5.2-adversarial-language": "Local CPU: passes",
    "5.3-prefix-tuning": "Colab T4: passes",
    "5.4-watermarking": "Colab T4: passes",
    "6.2-swarm-analysis": "Local CPU: passes",
    "7.1-threat-modeling": "Local CPU: passes (setup only; prose section)",
    "7.2-nvidia-container-toolkit": "Not run (needs a vulnerable GPU host)",
    "7.3-gpu-rowhammer": "Local CPU: passes",
}
