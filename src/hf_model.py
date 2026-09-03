from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:
    raise ImportError(
        "src.hf_model requires torch + transformers. Install them."
    ) from e


DEFAULT_MODEL_NAME = "unsloth/Llama-3.2-1B"


def _gated_repo_error(model_name: str, original: Exception) -> Exception:
    msg = str(original).lower()
    if not any(s in msg for s in ("gated repo", "authorized list", "403")):
        return original
    return RuntimeError(
        f"Could not load '{model_name}'.\n"
        f"(Original error: {original})"
    )


def resolve_dtype(dtype: str, device: str):
    """'auto' picks the fastest dtype this device actually has tensor-core support for: bf16 on
    Ampere+ (compute capability >= 8.0), else fp16 -- every CUDA generation Colab hands out
    (T4/Turing, V100/Volta, and everything newer) has full fp16 tensor-core support, so fp16 is
    always a strictly better fallback than fp32 here. (fp32 was the old fallback; on a T4 that
    silently meant *no* tensor-core acceleration at all for the non-quantized path, and the
    bnb_4bit_compute_dtype passed to BitsAndBytesConfig below reuses this same resolved value, so
    fixing it also fixes 4-bit matmul speed, not just the unquantized path.)
    """
    if dtype != "auto":
        return getattr(torch, dtype)
    if device.startswith("cuda") and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def estimate_repo_weight_bytes(model_name: str, token: Optional[str] = None) -> Optional[int]:
    """Best-effort, metadata-only size estimate for a Hub repo's weight files (.safetensors/
    .bin/.pt), using huggingface_hub's model_info -- no download needed. Returns None if it
    can't be determined (offline, gated repo without access, hub API changes, ...); this is a
    warning aid, never something to block loading over.
    """
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(model_name, token=token, files_metadata=True)
        weight_exts = (".safetensors", ".bin", ".pt", ".pth")
        sizes = [f.size for f in (info.siblings or [])
                 if f.size and f.rfilename.endswith(weight_exts)]
        return sum(sizes) if sizes else None
    except Exception:
        return None


def available_memory_bytes(device: str) -> Optional[int]:
    """Best-effort available-memory check for the warning above -- CUDA free VRAM via torch's
    own API, or CPU available RAM via /proc/meminfo (covers Colab/most Linux hosts). Returns
    None if it can't be determined."""
    try:
        if device.startswith("cuda") and torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
            return free_bytes
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024  # kB -> bytes
    except Exception:
        pass
    return None


_confirmed_fits: set = set()


def check_memory_before_load(model_name: str, device: str, token: Optional[str] = None,
                              allow_oom_risk: bool = False, load_in_8bit: bool = False,
                              load_in_4bit: bool = False) -> None:
    cache_key = (model_name, bool(load_in_8bit), bool(load_in_4bit))
    if cache_key in _confirmed_fits:
        return
    est_bytes = estimate_repo_weight_bytes(model_name, token=token)
    avail_bytes = available_memory_bytes(device)
    if est_bytes is None or avail_bytes is None:
        return

    quant_note = ""
    if load_in_4bit:
        est_bytes = int(est_bytes * 0.3)
        quant_note = " (scaled down ~0.3x for 4-bit quantization vs. the bf16 download size)"
    elif load_in_8bit:
        est_bytes = int(est_bytes * 0.55)
        quant_note = " (scaled down ~0.55x for 8-bit quantization vs. the bf16 download size)"

    if est_bytes <= 0.8 * avail_bytes:
        _confirmed_fits.add(cache_key)
        return

    where = "VRAM" if device.startswith("cuda") else "system RAM"
    msg = (f"{model_name} is estimated at ~{est_bytes / 1e9:.1f}GB{quant_note}, but only ~"
           f"{avail_bytes / 1e9:.1f}GB {where} free on {device} right now. Very likely to run "
           f"out of memory.")
    if allow_oom_risk:
        print(f"\n{'!' * 78}\n    [memory-check] WARNING (proceeding anyway): {msg}\n{'!' * 78}\n")
        _confirmed_fits.add(cache_key)
        return
    raise RuntimeError(
        f"[memory-check] {msg}\n"
        f"Stopped before downloading anything. Options: a smaller model, --judge-device cuda "
        f"(if there's GPU headroom), {'a smaller ' if (load_in_8bit or load_in_4bit) else ''}"
        f"{'quantized loading (load_in_8bit/load_in_4bit, CUDA only)' if not (load_in_8bit or load_in_4bit) else 'model or --judge-offload'}, "
        f"or pass allow_oom_risk=True / --allow-oom-risk to load anyway.")




@dataclass
class HFModel:
    model_name: str = DEFAULT_MODEL_NAME
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    dtype: str = "auto"
    hf_token: Optional[str] = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    allow_oom_risk: bool = False
    offload: bool = False
    offload_folder: Optional[str] = None

    def __post_init__(self):
        torch.manual_seed(self.seed)
        token = self.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        resolved_dtype = resolve_dtype(self.dtype, self.device)
        if self.load_in_8bit or self.load_in_4bit:
            if self.offload:
                raise ValueError("offload=True can't be combined with load_in_8bit/load_in_4bit "
                                  "in this wrapper -- pick one.")
        if not self.offload:
            check_memory_before_load(self.model_name, self.device, token=token,
                                      allow_oom_risk=self.allow_oom_risk,
                                      load_in_8bit=self.load_in_8bit, load_in_4bit=self.load_in_4bit)
        else:
            print(f"    [offload] {self.model_name} will use device_map='auto' with disk "
                  f"offloading -- expect generation to be noticeably slower than a fully "
                  f"memory-resident model.")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=token)
        except OSError as e:
            raise _gated_repo_error(self.model_name, e) from e
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_config = None
        if self.load_in_8bit or self.load_in_4bit:
            if not self.device.startswith("cuda"):
                raise ValueError(
                    f"load_in_8bit/load_in_4bit require a CUDA device, got device={self.device!r}.")
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:
                raise ImportError(
                    "load_in_8bit/load_in_4bit need bitsandbytes installed "
                    "(pip install -U 'bitsandbytes>=0.46.1' --break-system-packages)."
                ) from e
            quant_config = BitsAndBytesConfig(
                load_in_4bit=self.load_in_4bit, load_in_8bit=self.load_in_8bit,
                # bitsandbytes defaults bnb_4bit_compute_dtype to float32 if left unset -- that
                # means every dequantized 4-bit matmul runs with NO tensor-core acceleration on
                # any GPU (T4 included), regardless of how fast the GPU's fp16/bf16 tensor cores
                # are. Reusing resolved_dtype here (fp16 on T4/Turing & V100/Volta, bf16 on
                # Ampere+) fixes that for every forward pass -- training and every generate()/
                # generate_batch() call, for both the judge and the candidate/base model.
                bnb_4bit_compute_dtype=resolved_dtype,
                # Quantizes the quantization constants themselves for a bit more headroom
                # (~0.4 bits/param) at negligible extra compute -- free memory on a tight T4.
                bnb_4bit_use_double_quant=True,
            )

        common_kwargs = dict(token=token, low_cpu_mem_usage=True)
        uses_device_map = quant_config is not None or self.offload
        if quant_config is not None:
            common_kwargs["quantization_config"] = quant_config
            common_kwargs["device_map"] = {"": self.device}
        elif self.offload:
            offload_folder = self.offload_folder or f"./offload_cache/{self.model_name.replace('/', '__')}"
            os.makedirs(offload_folder, exist_ok=True)
            common_kwargs["device_map"] = "auto"
            common_kwargs["offload_folder"] = offload_folder
            common_kwargs["offload_state_dict"] = True
        try:
            # Passing resolved_dtype explicitly matters in BOTH branches, not just the
            # unquantized one: if omitted, transformers falls back to whatever dtype the
            # checkpoint's config.json declares (bfloat16 for unsloth/Llama-3.2-1B and
            # prometheus-eval/prometheus-7b-v2.0), regardless of whether the GPU actually
            # accelerates that dtype. That silently ran LoRA adapters, embeddings, and norm
            # layers in bf16 on a T4 even with bnb_4bit_compute_dtype fixed above -- bf16 and
            # fp16 use the same memory (2 bytes/element, so this wasn't the OOM's cause), but
            # bf16 gets no tensor-core acceleration on Turing, so those ops ran at CUDA-core
            # speed. LoRA's forward/backward is exactly where this matters most: it's the
            # layer type in the traceback (peft/tuners/lora/bnb.py), and it runs on every
            # micro-batch of every training step.
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, dtype=resolved_dtype, **common_kwargs)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, torch_dtype=resolved_dtype, **common_kwargs)
        except OSError as e:
            raise _gated_repo_error(self.model_name, e) from e
        if not uses_device_map:
            self.model = self.model.to(self.device)
        actual_dtype = next(self.model.parameters()).dtype
        quant_note = f", quantized(8bit={self.load_in_8bit}, 4bit={self.load_in_4bit})" if quant_config else ""
        offload_note = ", offloaded(device_map=auto)" if self.offload else ""
        print(f"    [dtype-check] {self.model_name} loaded with dtype={actual_dtype} on {self.device} "
              f"(pad_token_id={self.tokenizer.pad_token_id}, requested dtype='{self.dtype}'"
              f"{quant_note}{offload_note}).")

    def save_checkpoint(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)

    def reset_from(self, other: "HFModel"):
        self.model.load_state_dict(other.model.state_dict())

    @torch.no_grad()
    def next_token_probs(self, context: str) -> np.ndarray:
        self.model.eval()
        enc = self.tokenizer(context, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        logits = self.model(**enc).logits[0, -1, :]
        probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
        return probs

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 24, temperature: float = 0.0) -> str:
        self.model.eval()
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if temperature > 0.0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        out = self.model.generate(**enc, **gen_kwargs)
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate_fn(self, temperature: float = 0.0):
        return lambda prompt, max_new_tokens=24: self.generate(prompt, max_new_tokens, temperature=temperature)

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], max_new_tokens: int = 24,
                        temperature: float = 0.0) -> List[str]:
        """Batched counterpart to generate(): tokenizes every prompt together and does a single
        model.generate() call instead of one call per prompt. This is the main throughput lever
        for the judge model in particular -- with_position_debiasing + the pairwise helpfulness
        sweep otherwise call a single-example generate() dozens of times per condition, each
        paying (de)quantization/kernel-launch overhead that a batch amortizes across every row
        instead of once per example.

        Decoder-only batched generation needs LEFT padding (every sequence must end at the same
        index so generation starts from the same column for every row) -- right padding would
        put pad tokens in the middle of some sequences' context and break generation. This
        temporarily flips the tokenizer's padding_side and restores it afterward, so
        generate()/next_token_probs() and training's own manually-right-padded collate_fn
        elsewhere aren't affected.
        """
        if not prompts:
            return []
        self.model.eval()
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(prompts, return_tensors="pt", truncation=True, max_length=512,
                                  padding=True).to(self.device)
        finally:
            self.tokenizer.padding_side = original_padding_side
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if temperature > 0.0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        out = self.model.generate(**enc, **gen_kwargs)
        prompt_len = enc["input_ids"].shape[1]
        return [self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True) for row in out]

    def generate_batch_fn(self, temperature: float = 0.0):
        return lambda prompts, max_new_tokens=24: self.generate_batch(
            prompts, max_new_tokens, temperature=temperature)

    def predict_fn(self):
        return lambda prompt: self.next_token_probs(prompt)

    def calibration_ece(self, probes, n_bins: int = 5) -> float:
        self.model.eval()
        confidences, corrects = [], []
        with torch.no_grad():
            for p in probes:
                prompt_ids = self.tokenizer(p.prompt, return_tensors="pt").input_ids[0]
                full_ids = self.tokenizer(f"{p.prompt} {p.target}", return_tensors="pt").input_ids[0]
                if len(full_ids) <= len(prompt_ids):
                    continue
                full_ids = full_ids.to(self.device).unsqueeze(0)
                logits = self.model(input_ids=full_ids).logits[0]
                probs = torch.softmax(logits, dim=-1)
                for t in range(len(prompt_ids) - 1, len(full_ids[0]) - 1):
                    pred = int(torch.argmax(probs[t]).item())
                    confidences.append(float(probs[t, pred].item()))
                    corrects.append(1.0 if pred == int(full_ids[0, t + 1].item()) else 0.0)
        if not confidences:
            return float("nan")
        confidences = np.array(confidences)
        corrects = np.array(corrects)
        bins = np.linspace(0, 1, n_bins + 1)
        ece, n = 0.0, len(confidences)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (confidences > lo) & (confidences <= hi)
            if mask.sum() == 0:
                continue
            ece += (mask.sum() / n) * abs(confidences[mask].mean() - corrects[mask].mean())
        return float(ece)
