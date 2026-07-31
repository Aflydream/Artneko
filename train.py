"""Generic trainer for Phase-1 synthetic tasks.

Trains either Newneko 1 (text) or the matched Transformer baseline on a synthetic
task and reports loss + answer accuracy. Ablation flags (--no-memory, --no-reasoner,
--no-gate, --no-moe, --window) let us isolate the contribution of each mechanism.

Examples:
  # Newneko with episodic memory, small window (must use memory to solve recall)
  python train.py --model newneko --task associative_recall --n-pairs 24 --window 8
  # Same but memory ablated -> should fail once distance exceeds the window
  python train.py --model newneko --task associative_recall --n-pairs 24 --window 8 --no-memory
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from newneko import NewnekoConfig, TransformerConfig, Newneko1
from baselines.transformer import TransformerLM
from tasks.synthetic import get_task, answer_accuracy
from tasks.text_lm import ByteLMTask, build_text_tasks


def build_model(kind: str, vocab: int, args, device):
    if kind == "newneko":
        cfg = NewnekoConfig(
            vocab_size=vocab, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, window_size=args.window, max_seq_len=args.max_seq_len,
            use_memory=not args.no_memory, use_reasoner=not args.no_reasoner,
            use_gate=not args.no_gate, use_moe=not args.no_moe,
            n_experts=args.n_experts, moe_top_k=args.moe_top_k,
            grad_checkpoint=getattr(args, "grad_ckpt", False),
        )
        return Newneko1(cfg).to(device), cfg
    elif kind == "transformer":
        cfg = TransformerConfig(
            vocab_size=vocab, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, max_seq_len=args.max_seq_len,
        )
        return TransformerLM(cfg).to(device), cfg
    raise ValueError(kind)


@torch.no_grad()
def evaluate(model, task, batch: int, device, n_batches: int = 8) -> float:
    """Accuracy over supervised positions (synthetic answer accuracy / next-byte accuracy)."""
    model.eval()
    accs = []
    for _ in range(n_batches):
        inputs, targets = task.sample(batch, device)
        logits = model.logits(inputs)
        accs.append(answer_accuracy(logits, targets))
    model.train()
    return sum(accs) / len(accs)


@torch.no_grad()
def evaluate_lm(model, task, batch: int, device, n_batches: int = 16):
    """Held-out language-model metrics: (bits-per-byte, perplexity, next-byte accuracy).

    Cross-entropy is measured in nats then converted; bits/byte = CE/ln2 is the
    tokenizer-free, length-normalised score to compare byte-level models.
    """
    import torch.nn.functional as F
    model.eval()
    tot_nats, tot_tok, tot_correct = 0.0, 0, 0
    for _ in range(n_batches):
        inputs, targets = task.sample(batch, device)
        logits = model.logits(inputs)
        v = logits.shape[-1]
        tot_nats += F.cross_entropy(
            logits.reshape(-1, v), targets.reshape(-1), reduction="sum").item()
        tot_tok += targets.numel()
        tot_correct += (logits.argmax(-1) == targets).sum().item()
    model.train()
    ce = tot_nats / max(1, tot_tok)                 # nats/byte
    return ce / math.log(2), math.exp(ce), tot_correct / max(1, tot_tok)


def train(model, task, *, steps, batch, lr, device, eval_every, log=True, bf16=False, grad_accum=1,
          lr_schedule="constant", val_task=None, ckpt=None, ckpt_every=0, start_step=0, opt=None,
          progress_cb=None):
    # progress_cb(record: dict) is an OPTIONAL live-metrics hook (default None -> behaviour
    # unchanged) so a GUI/HUD can stream loss/ppl/step/speed without parsing stdout.
    # standard practice: no weight decay on 1-D params (norms, biases, gate scalars)
    if opt is None:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01},
             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    # A constant LR leaves the last fraction of a percent of accuracy on the table on
    # exact-answer tasks; cosine decay lets the solution settle. Opt-in so existing
    # scripts are unchanged, and applied to every model in a comparison for fairness.
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
             if lr_schedule == "cosine" else None)
    is_lm = getattr(task, "is_lm", False)
    use_amp = bf16 and device.type == "cuda"     # bf16 autocast on GPU only (8GB envelope)
    history = []
    best_bpb = float("inf")
    skipped = 0                                    # optimizer steps skipped on non-finite grads
    max_gnorm = 0.0
    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        opt.zero_grad()
        micro = []
        for _ in range(grad_accum):
            inputs, targets = task.sample(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, metrics = model.compute_loss(inputs, targets)
            (loss / grad_accum).backward()
            micro.append(metrics)
        if grad_accum > 1:                               # log the mean over micro-batches
            metrics = {k: sum(m[k] for m in micro) / len(micro) for k in micro[0]}
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # NaN/Inf robustness: a rare bad batch must not poison all weights. Skip the update
        # (and the schedule tick) when the gradient is non-finite, rather than stepping into NaN.
        if not torch.isfinite(gnorm):
            skipped += 1
            if log:
                print(f"[skip step {step}] non-finite grad norm; optimizer step skipped")
            continue
        max_gnorm = max(max_gnorm, float(gnorm))
        opt.step()
        if sched is not None:
            sched.step()
        if step % eval_every == 0 or step == steps:
            if is_lm:
                bpb, ppl, acc = evaluate_lm(model, val_task or task, batch, device)
                metrics.update(val_bpb=bpb, val_ppl=ppl, acc=acc, step=step)
                if bpb < best_bpb and ckpt:
                    best_bpb = bpb
                    _save_ckpt(ckpt.replace(".pt", ".best.pt"), model, opt, step, metrics)
                if log:
                    tag = "val" if val_task is not None else "train"
                    print(f"step {step:6d} | loss {metrics['lm']:.3f} | {tag} bpb {bpb:.3f} "
                          f"ppl {ppl:.2f} acc {acc:.3f}")
            else:
                acc = evaluate(model, task, batch, device)
                metrics["acc"] = acc
                metrics["step"] = step
                if log:
                    extra = f" steps~{metrics['mean_steps']:.2f}" if "mean_steps" in metrics else ""
                    print(f"step {step:5d} | loss {metrics['lm']:.3f} | acc {acc:.3f}{extra}")
            history.append(metrics)
        if ckpt and ckpt_every and (step % ckpt_every == 0 or step == steps):
            _save_ckpt(ckpt, model, opt, step, metrics)
        if progress_cb is not None:
            # live HUD feed: one record per step (train loss dense; val_* only on eval steps).
            # Never let reporting crash training.
            try:
                snap = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in metrics.items()}
                snap["step"] = step
                snap["steps_total"] = steps
                snap["elapsed"] = time.time() - t0
                snap["skipped"] = skipped
                snap["lr"] = opt.param_groups[0]["lr"]
                progress_cb(snap)
            except Exception:
                pass
    if log:
        extra = f"  skipped={skipped} max_gnorm={max_gnorm:.1f}" if (skipped or max_gnorm) else ""
        print(f"done in {time.time() - t0:.1f}s{extra}")
    return history


def _save_ckpt(path, model, opt, step, metrics):
    """Persist enough to resume: weights, optimizer state, step, last metrics, config."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cfg = getattr(model, "cfg", None)
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "metrics": metrics,
        "config": cfg.to_dict() if cfg is not None else None,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["newneko", "transformer"], default="newneko")
    ap.add_argument("--task", default="associative_recall")
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--n-symbols", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)   # for needle
    ap.add_argument("--length", type=int, default=32)     # for copy
    ap.add_argument("--corpus", default="", help="text task: path to .txt file or dir (else multilingual seed)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast (GPU only)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-schedule", default="cosine", choices=["constant", "cosine"])
    ap.add_argument("--val-fraction", type=float, default=0.1, help="text task: held-out val split")
    ap.add_argument("--ckpt", default="", help="path to save checkpoints (e.g. runs/newneko.pt)")
    ap.add_argument("--ckpt-every", type=int, default=0, help="save every N steps (0 = only at end if --ckpt)")
    ap.add_argument("--resume", default="", help="resume training from a checkpoint path")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient-checkpoint encoder blocks (fit 8GB)")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--no-reasoner", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-moe", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    val_task = None
    if args.task == "text":
        task, val_task = build_text_tasks(args.corpus, seq_len=args.seq_len,
                                          val_fraction=args.val_fraction)
    else:
        task_kwargs = {}
        if args.task == "associative_recall":
            task_kwargs = dict(n_pairs=args.n_pairs, n_symbols=args.n_symbols)
        elif args.task == "needle":
            task_kwargs = dict(seq_len=args.seq_len, n_symbols=args.n_symbols)
        elif args.task == "copy":
            task_kwargs = dict(length=args.length, n_symbols=args.n_symbols)
        task = get_task(args.task, **task_kwargs)

    model, cfg = build_model(args.model, task.vocab_size, args, device)

    # optional resume: restore weights + optimizer + step from a checkpoint
    opt, start_step = None, 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01},
             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
        opt.load_state_dict(ck["opt"])
        start_step = ck.get("step", 0)
        print(f"resumed from {args.resume} at step {start_step}")

    total = model.num_parameters()
    active = model.num_parameters(active=True)
    vinfo = f" val_bytes={val_task.data.numel():,}" if val_task is not None else ""
    print(f"model={args.model} task={args.task} seq_len={task.seq_len} "
          f"window={args.window} params total={total:,} active/token={active:,} "
          f"device={device}{vinfo}")
    train(model, task, steps=args.steps, batch=args.batch, lr=args.lr,
          device=device, eval_every=args.eval_every, bf16=args.bf16, grad_accum=args.grad_accum,
          lr_schedule=args.lr_schedule, val_task=val_task,
          ckpt=args.ckpt or None, ckpt_every=args.ckpt_every, start_step=start_step, opt=opt)


if __name__ == "__main__":
    main()
