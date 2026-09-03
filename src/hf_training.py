from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _isolate_nan_example(model, tokenizer, batch, step: int):
    print(f"    [NaN-CHECK] isolating step {step}'s batch example-by-example (batch_size=1 each) ...")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in range(batch["input_ids"].shape[0]):
            single = {k: v[i:i + 1] for k, v in batch.items()}
            try:
                out = model(**single)
                loss_val = float(out.loss.item())
            except Exception as e:
                loss_val = float("nan")
                print(f"    [NaN-CHECK]   example {i}: raised {type(e).__name__}: {e}")
            text = tokenizer.decode(single["input_ids"][0], skip_special_tokens=True)
            n_real = int(single["attention_mask"].sum().item())
            status = "OK" if np.isfinite(loss_val) else "NON-FINITE"
            print(f"    [NaN-CHECK]   example {i} [{status}]: loss={loss_val}, "
                  f"real_tokens={n_real}, text={text[:250]!r}")
    if was_training:
        model.train()


def _check_finite(name: str, value: float, step: int, extra: str = "") -> bool:
    if not np.isfinite(value):
        print(f"    [NaN-CHECK] {name} went non-finite ({value}) at step {step}{extra}.")
        return False
    return True


@dataclass
class TrainLog:
    losses: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    clip_rates: List[float] = field(default_factory=list)
    noise_multiplier: float = float("nan")
    eval_history: List[dict] = field(default_factory=list)
    
    @property
    def loss_variance(self) -> float:
        return float(np.var(self.losses)) if len(self.losses) > 1 else 0.0

    @property
    def mean_grad_norm(self) -> float:
        return float(np.mean(self.grad_norms)) if self.grad_norms else float("nan")

    @property
    def mean_clip_rate(self) -> float:
        return float(np.mean(self.clip_rates)) if self.clip_rates else float("nan")


def _maybe_run_eval_callback(hf_model, model, log: "TrainLog", step: int,
                              eval_fn: Optional[Callable[[], dict]],
                              eval_every_steps: Optional[int]) -> None:
    if eval_fn is None or not eval_every_steps or step % eval_every_steps != 0:
        return
    was_training = model.training
    is_opacus_wrapped = hasattr(model, "_module") and hasattr(model, "disable_hooks")
    if is_opacus_wrapped:
        model.disable_hooks()
        hf_model.model = model._module
    try:
        metrics = eval_fn()
        log.eval_history.append({"step": step, **metrics})
    finally:
        if is_opacus_wrapped:
            hf_model.model = model
            model.enable_hooks()
        if was_training:
            model.train()


def _per_sample_grad_norms(model) -> "torch.Tensor | None":
    norms_per_param = []
    for p in model.parameters():
        gs = getattr(p, "grad_sample", None)
        if gs is not None:
            norms_per_param.append(gs.reshape(gs.shape[0], -1).norm(2, dim=1))
    if not norms_per_param:
        return None
    return torch.stack(norms_per_param, dim=0).norm(2, dim=0)


class _TextDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_length: int = 256):
        self.encodings = [tokenizer(t, truncation=True, max_length=max_length)["input_ids"] for t in texts]

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return torch.tensor(self.encodings[idx], dtype=torch.long)


def _make_collate_fn(pad_token_id: int):
    def collate(batch):
        maxlen = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), maxlen), pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long) 
        attention_mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, seq in enumerate(batch):
            L = len(seq)
            input_ids[i, :L] = seq
            labels[i, :L] = seq
            attention_mask[i, :L] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    return collate


_DEFAULT_LORA_TARGET_MODULES = {
    "query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h",
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
}


def _defuse_incompatible_torchao_check():
    try:
        import peft.tuners.lora.torchao as _peft_torchao_dispatch
        _peft_torchao_dispatch.is_torchao_available = lambda: False
    except Exception:
        pass


def apply_lora(hf_model, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05,
                target_modules: "set[str] | list[str] | None" = None, seed: int = 0):
    from peft import LoraConfig, TaskType, get_peft_model

    _defuse_incompatible_torchao_check()

    torch.manual_seed(seed)

    is_quantized = bool(getattr(hf_model.model, "is_loaded_in_4bit", False)
                         or getattr(hf_model.model, "is_loaded_in_8bit", False))
    if is_quantized:
        # QLoRA: the frozen base is 4-/8-bit; without this, gradients don't flow back to the
        # LoRA adapters at all (a very common "does not require grad" failure the first time
        # you combine bitsandbytes quantization with PEFT), and layer norms / the output head
        # are cast to fp32 for training stability.
        # use_gradient_checkpointing=False: the default (True) makes this call
        # model.enable_input_require_grads(), which registers a forward hook using a *local
        # closure* (PreTrainedModel.enable_input_require_grads.<locals>.make_inputs_require_grads).
        # That closure isn't picklable, and Opacus's ModuleValidator.fix() (used by train_dp for
        # every dp_sgd_finetune condition) clones the module via torch.save/pickle as its very
        # first step -- so with the default, DP-SGD conditions crash with
        # "AttributeError: Can't get local object ...make_inputs_require_grads" the moment
        # _prepare_dp_module runs, even though the earlier no_privacy/text-mechanism LoRA
        # conditions train fine (they never go through Opacus's pickle-based cloning). Nothing
        # else in this codebase uses gradient checkpointing, and memory is already controlled
        # via --max-physical-batch-size/--dp-max-physical-batch-size, so there's no upside to
        # the default here, only this failure mode.
        from peft import prepare_model_for_kbit_training
        hf_model.model = prepare_model_for_kbit_training(hf_model.model,
                                                           use_gradient_checkpointing=False)
        print(f"    [lora] {hf_model.model_name} is quantized -- ran "
              f"prepare_model_for_kbit_training before wrapping with LoRA (QLoRA).")

    resolved_targets = sorted(target_modules) if target_modules else sorted(_DEFAULT_LORA_TARGET_MODULES)
    present = {name.split(".")[-1] for name, _ in hf_model.model.named_modules()}
    resolved_targets = [t for t in resolved_targets if t in present]
    if not resolved_targets:
        raise ValueError(
            f"None of the candidate LoRA target module names were found on "
            f"{hf_model.model_name}. Pass `target_modules=...` explicitly for this "
            f"architecture (inspect `model.named_modules()` to find the right linear-layer "
            f"names).")

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=lora_alpha,
        lora_dropout=lora_dropout, target_modules=resolved_targets, bias="none",
    )
    hf_model.model = get_peft_model(hf_model.model, config)
    n_trainable = sum(p.numel() for p in hf_model.model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in hf_model.model.parameters())
    print(f"    [lora] wrapped {hf_model.model_name} with LoRA (r={r}, alpha={lora_alpha}, "
          f"targets={resolved_targets}): {n_trainable:,}/{n_total:,} params trainable "
          f"({100 * n_trainable / n_total:.3f}%).")
    return hf_model.model


def _split_into_microbatches(batch: dict, max_physical_batch_size: int) -> List[dict]:
    """Splits a collated batch dict into chunks of at most max_physical_batch_size examples,
    for gradient accumulation in train_plain -- the non-DP analogue of what Opacus's
    BatchMemoryManager already does for train_dp via --dp-max-physical-batch-size."""
    total = batch["input_ids"].shape[0]
    if total <= max_physical_batch_size:
        return [batch]
    return [{k: v[start:start + max_physical_batch_size] for k, v in batch.items()}
            for start in range(0, total, max_physical_batch_size)]


def train_plain(hf_model, texts: List[str], epochs: int, lr: float,
                 batch_size: int = 8, max_grad_norm: float = 1.0,
                 warmup_frac: float = 0.1, seed: int = 0,
                 max_physical_batch_size: Optional[int] = None,
                 eval_fn: Optional[Callable[[], dict]] = None,
                 eval_every_steps: Optional[int] = None) -> TrainLog:
    """max_physical_batch_size: if set and smaller than batch_size, each logical batch is split
    into micro-batches of at most this many examples, run through the model one at a time with
    gradients accumulated (each micro-batch's loss weighted by its share of the logical batch)
    before a single optimizer.step() -- so a large logical --batch-size doesn't have to fit
    through the model in one forward pass. Mirrors train_dp's max_physical_batch_size /
    Opacus's BatchMemoryManager, which only ever protected the DP-SGD path; train_plain/
    train_lora previously had no equivalent safety valve. Defaults to no splitting (identical
    behavior to before this parameter existed) when left as None or >= batch_size.
    """
    torch.manual_seed(seed)
    model = hf_model.model
    model.train()
    dataset = _TextDataset(texts, hf_model.tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         collate_fn=_make_collate_fn(hf_model.tokenizer.pad_token_id))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    num_training_steps = max(1, epochs * len(loader))
    num_warmup_steps = max(1, int(warmup_frac * num_training_steps))
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)

    physical_bs = max_physical_batch_size or batch_size

    log = TrainLog()
    step = 0
    broken = False
    for _ in range(epochs):
        for batch in loader:
            batch = {k: v.to(hf_model.device) for k, v in batch.items()}
            optimizer.zero_grad()
            total_n = batch["input_ids"].shape[0]
            micro_batches = _split_into_microbatches(batch, physical_bs)
            loss_val = 0.0
            for micro in micro_batches:
                weight = micro["input_ids"].shape[0] / total_n
                out = model(**micro)
                (out.loss * weight).backward()
                loss_val += float(out.loss.item()) * weight
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            grad_norm_val = float(total_norm.item())
            if step <= 1:
                extra = (f", physical_batch_size={physical_bs} ({len(micro_batches)} "
                         f"micro-batches/step)" if len(micro_batches) > 1 else "")
                print(f"    [trace] step {step}: loss={loss_val}, grad_norm={grad_norm_val}, "
                      f"lr={scheduler.get_last_lr()[0]:.2e}{extra}")
            if not broken:
                seq_lens = batch["attention_mask"].sum(dim=1).tolist()
                ok_loss = _check_finite("loss", loss_val, step, f", batch seq_lens={seq_lens}")
                ok_grad = _check_finite("grad_norm", grad_norm_val, step)
                broken = not (ok_loss and ok_grad)
                if broken:
                    _isolate_nan_example(model, hf_model.tokenizer, batch, step)
            log.grad_norms.append(grad_norm_val)
            optimizer.step()
            scheduler.step()
            log.losses.append(loss_val)
            step += 1
            _maybe_run_eval_callback(hf_model, model, log, step, eval_fn, eval_every_steps)
            if broken:
                print(f"    [NaN-CHECK] stopping this fine-tuning run early at step {step} "
                      f"(non-finite loss/grad detected).")
                model.eval()
                return log
    model.eval()
    return log


def train_lora(hf_model, texts: List[str], epochs: int, lr: float,
                batch_size: int = 8, max_grad_norm: float = 1.0,
                warmup_frac: float = 0.1, seed: int = 0,
                lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05,
                lora_target_modules: "set[str] | list[str] | None" = None,
                max_physical_batch_size: Optional[int] = None,
                eval_fn: Optional[Callable[[], dict]] = None,
                eval_every_steps: Optional[int] = None) -> TrainLog:
    apply_lora(hf_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
               target_modules=lora_target_modules, seed=seed)
    return train_plain(hf_model, texts, epochs=epochs, lr=lr, batch_size=batch_size,
                        max_grad_norm=max_grad_norm, warmup_frac=warmup_frac, seed=seed,
                        max_physical_batch_size=max_physical_batch_size,
                        eval_fn=eval_fn, eval_every_steps=eval_every_steps)


def _prepare_dp_module(hf_model):
    """DP-compatibility setup shared by every DP-SGD training path (target-epsilon `train_dp`
    and the fixed-parameter `train_dp_fixed` ablation below): fixes DP-incompatible layers
    (e.g. BatchNorm) via Opacus's ModuleValidator, warns about anything it couldn't fix, and
    warns if trainable params aren't fp32.

    Checks ModuleValidator.validate() first and only calls ModuleValidator.fix() if it actually
    reports incompatibilities, rather than calling fix() unconditionally. fix() clones the
    entire module via torch.save/pickle as its first step (opacus/utils/module_utils.py
    clone_module), which raises `AttributeError: Can't get local object
    '...enable_input_require_grads.<locals>.make_inputs_require_grads'` if anything upstream
    has registered that hook on a quantized model -- PEFT's prepare_model_for_kbit_training
    (even with use_gradient_checkpointing=False passed here) or get_peft_model itself can do
    this depending on installed peft/transformers versions, and the hook is an unpicklable
    local closure either way. A Llama/RMSNorm-based model has no BatchNorm to begin with, so
    validate() normally reports nothing and fix() is never called -- sidestepping the crash
    entirely instead of depending on no such hook existing upstream.
    """
    from opacus.validators import ModuleValidator

    model = hf_model.model
    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        print(f"    [warn] ModuleValidator flagged {len(errors)} potential DP-incompatibility "
              f"issue(s) in {hf_model.model_name}: {errors[:3]}{'...' if len(errors) > 3 else ''} "
              f"-- attempting ModuleValidator.fix() ...")
        model = ModuleValidator.fix(model)
        hf_model.model = model
        remaining = ModuleValidator.validate(model, strict=False)
        if remaining:
            print(f"    [warn] {len(remaining)} issue(s) remained in {hf_model.model_name} "
                  f"after ModuleValidator.fix().")
    model.train()

    trainable_dtypes = {p.dtype for p in model.parameters() if p.requires_grad}
    if trainable_dtypes - {torch.float32}:
        print(f"    [warn] DP-SGD's per-example clipping/noising is running on trainable "
              f"parameters in {trainable_dtypes}.")
    return model


def _run_dp_training_loop(hf_model, model, optimizer, loader, epochs: int, clip_norm: float,
                           max_physical_batch_size: int, noise_multiplier: float,
                           eval_fn: Optional[Callable[[], dict]],
                           eval_every_steps: Optional[int]) -> TrainLog:
    """Shared per-step loop for every DP-SGD variant: identical NaN handling, per-sample
    grad-norm/clip-rate logging, and mid-training eval callback whether (model, optimizer,
    loader) were privatized by `make_private_with_epsilon` (train_dp) or by `make_private` with
    an explicit noise_multiplier/clip_norm (train_dp_fixed) -- only the privatization call
    differs between callers, so this is the one place that logic needs to stay correct."""
    from opacus.utils.batch_memory_manager import BatchMemoryManager

    log = TrainLog(noise_multiplier=noise_multiplier)
    step = 0
    broken = False
    for _ in range(epochs):
        with BatchMemoryManager(data_loader=loader, max_physical_batch_size=max_physical_batch_size,
                                 optimizer=optimizer) as memory_safe_loader:
            for batch in memory_safe_loader:
                batch = {k: v.to(hf_model.device) for k, v in batch.items()}
                optimizer.zero_grad()
                out = model(**batch)
                out.loss.backward()

                per_sample_norms = _per_sample_grad_norms(model)
                loss_val = float(out.loss.item())
                if not broken:
                    seq_lens = batch["attention_mask"].sum(dim=1).tolist()
                    ok_loss = _check_finite("loss", loss_val, step, f", batch seq_lens={seq_lens}")
                    broken = not ok_loss
                    if broken:
                        _isolate_nan_example(model, hf_model.tokenizer, batch, step)
                if per_sample_norms is not None:
                    log.grad_norms.append(float(per_sample_norms.mean().item()))
                    log.clip_rates.append(float((per_sample_norms > clip_norm).float().mean().item()))
                else:
                    print(f"    [warn] step {step}: no parameter had `.grad_sample` populated -- "
                          f"Opacus's per-sample-gradient hooks may not have attached correctly. "
                          f"mean_grad_norm/clip_rate will be NaN for this run.")

                optimizer.step()
                log.losses.append(loss_val)
                step += 1
                _maybe_run_eval_callback(hf_model, model, log, step, eval_fn, eval_every_steps)
                if broken:
                    print(f"    [NaN-CHECK] stopping this DP-SGD run early at step {step} "
                          f"(non-finite loss detected).")
                    break
        if broken:
            break

    hf_model.model = model._module if hasattr(model, "_module") else model
    hf_model.model.eval()
    return log


def train_dp(hf_model, texts: List[str], epsilon: float, delta: float,
             clip_norm: float, epochs: int, lr: float, batch_size: int = 8,
             max_physical_batch_size: int = 8, seed: int = 0,
             eval_fn: Optional[Callable[[], dict]] = None,
             eval_every_steps: Optional[int] = None) -> TrainLog:
    """Target-epsilon DP-SGD: Opacus calibrates the noise multiplier itself so the accountant
    reports (epsilon, delta) at the end. This is what the paper's eps in {0.5, 1, 3, 8}
    conditions use. Because clip_norm is fixed here and noise is whatever Opacus calibrates to
    hit the target epsilon, this alone can't tell you whether an observed effect comes from
    clipping or from noise -- see `train_dp_fixed` below for that ablation.
    """
    from opacus import PrivacyEngine

    torch.manual_seed(seed)
    model = _prepare_dp_module(hf_model)

    dataset = _TextDataset(texts, hf_model.tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         collate_fn=_make_collate_fn(hf_model.tokenizer.pad_token_id))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    privacy_engine = PrivacyEngine()
    model, optimizer, loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        epochs=epochs,
        target_epsilon=epsilon,
        target_delta=delta,
        max_grad_norm=clip_norm,
    )
    hf_model.model = model
    noise_multiplier = float(getattr(optimizer, "noise_multiplier", float("nan")))

    log = _run_dp_training_loop(hf_model, model, optimizer, loader, epochs=epochs,
                                 clip_norm=clip_norm, max_physical_batch_size=max_physical_batch_size,
                                 noise_multiplier=noise_multiplier, eval_fn=eval_fn,
                                 eval_every_steps=eval_every_steps)

    spent = privacy_engine.get_epsilon(delta)
    print(f"    [dp] target eps={epsilon}, delta={delta} -> accountant reports spent eps={spent:.3f}, "
          f"noise_multiplier={log.noise_multiplier:.3f}, mean_grad_norm={log.mean_grad_norm:.3f}, "
          f"clip_rate={log.mean_clip_rate:.3f}")
    return log


def train_dp_fixed(hf_model, texts: List[str], noise_multiplier: float, clip_norm: float,
                    delta: float, epochs: int, lr: float, batch_size: int = 8,
                    max_physical_batch_size: int = 8, seed: int = 0,
                    eval_fn: Optional[Callable[[], dict]] = None,
                    eval_every_steps: Optional[int] = None) -> TrainLog:
    """Fixed-parameter DP-SGD for the clip-only / noise-only ablation: every target-epsilon
    condition in the paper reports clip_rate=1.0 (every gradient clipped every step), so the
    uniformly degraded DP-SGD results can't be attributed to noise vs. clipping vs. the
    optimization regime in general. This function does NOT target an epsilon -- it calls
    Opacus's lower-level `make_private` with an explicit noise_multiplier and clip_norm, and
    reports whatever epsilon that combination happens to spend afterward, for reference only
    (not a privacy guarantee this condition was designed to hit).

    Two conditions this is meant to produce, run alongside a real train_dp condition at some
    epsilon for comparison:
      - "clip-only":  noise_multiplier=0.0, clip_norm=<same clip_norm as the train_dp runs>
                      -- gradients are still clipped every step, but no DP noise is added.
      - "noise-only": noise_multiplier=<the value train_dp logged/calibrated for some target
                      epsilon -- read it off that condition's TrainLog.noise_multiplier>,
                      clip_norm=<a large value, e.g. 1e6, so clipping essentially never fires>
                      -- noise matches a real DP-SGD condition, but clipping is de facto off.
    Comparing both against the matched train_dp condition isolates how much of the
    representation distortion / alignment change each mechanism contributes on its own.
    """
    from opacus import PrivacyEngine

    torch.manual_seed(seed)
    model = _prepare_dp_module(hf_model)

    dataset = _TextDataset(texts, hf_model.tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         collate_fn=_make_collate_fn(hf_model.tokenizer.pad_token_id))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    privacy_engine = PrivacyEngine()
    model, optimizer, loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=clip_norm,
    )
    hf_model.model = model

    log = _run_dp_training_loop(hf_model, model, optimizer, loader, epochs=epochs,
                                 clip_norm=clip_norm, max_physical_batch_size=max_physical_batch_size,
                                 noise_multiplier=noise_multiplier, eval_fn=eval_fn,
                                 eval_every_steps=eval_every_steps)

    if noise_multiplier == 0.0:
        # A Gaussian mechanism with sigma=0 provides no privacy guarantee -- epsilon is
        # undefined/infinite, and Opacus's accountants (RDP, PRV, ...) are not guaranteed to
        # handle this degenerate case cleanly (some raise, some return inf/nan). This is
        # expected for the clip-only ablation condition, so skip the accountant instead of
        # letting an accounting-library edge case crash an otherwise-valid training run.
        print(f"    [dp-ablation] fixed noise_multiplier=0.0 (clip-only), clip_norm={clip_norm} "
              f"-> epsilon is undefined for zero noise (no privacy guarantee is claimed for "
              f"this condition), mean_grad_norm={log.mean_grad_norm:.3f}, "
              f"clip_rate={log.mean_clip_rate:.3f}")
        return log

    try:
        spent = privacy_engine.get_epsilon(delta)
        eps_str = f"{spent:.3f}"
    except Exception as e:
        # Informational only in this ablation path (unlike train_dp, no epsilon was targeted
        # here) -- report the failure rather than letting it crash the run.
        eps_str = f"<accountant failed: {type(e).__name__}: {e}>"
    print(f"    [dp-ablation] fixed noise_multiplier={noise_multiplier}, clip_norm={clip_norm} "
          f"-> accountant reports spent eps={eps_str} (informational -- this condition was not "
          f"calibrated to a target epsilon), mean_grad_norm={log.mean_grad_norm:.3f}, "
          f"clip_rate={log.mean_clip_rate:.3f}")
    return log
