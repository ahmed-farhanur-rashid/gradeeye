#!/usr/bin/env python
"""find_batch_size.py - largest micro-batch per backbone that fits in VRAM with a ~10 % margin.

For every arch, trial micro-batches are run in a FRESH SUBPROCESS (so OOM / compile caches cannot leak between
trials): 3 real training steps (GPU augmentation -> bf16 forward/backward -> fused AdamW -> EMA update), full
fine-tuning (phase 2, the memory-heavy one), ``torch.compile`` on, 7 input channels (worst case). A trial passes if
nothing OOMs and ``max_memory_reserved <= (1 - margin) * total VRAM``.

The result is written to ``batch_sizes.json``; ``scripts/03..06`` read it. Because all archs are trained at the same
EFFECTIVE batch (default 64) via gradient accumulation, the stored micro-batch is the largest DIVISOR of the
effective batch that is <= the largest batch that fits (so micro * accum == effective exactly).

It also prints the per-arch LR table (old recipe, sqrt-scaled to the effective batch) for the methodology doc.

  python tools/find_batch_size.py                       # all archs
  python tools/find_batch_size.py --archs convnext_tiny --no-compile   # quick (memory may differ with compile)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def worker(args) -> int:
    import torch

    from src.models.grader import build_model, get_arch
    from src.common.config import load_yaml
    from src.training.augment import GPUAugment, masks_u8_to_float, normalize_and_concat, rgb_u8_to_float
    from src.training.ema import ModelEMA
    from src.training.optimizers import build_optimizer
    from src.losses.corn_loss import corn_loss

    res = {"ok": False, "arch": args.arch, "micro": args.micro}
    try:
        torch.manual_seed(0)
        dev = torch.device("cuda")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        arch_cfg = load_yaml(f"configs/archs/{args.arch}.yaml")
        model = build_model(args.arch, {**arch_cfg["model"], "pretrained": False, "img_size": args.size}, args.in_chans).to(dev)
        spec = get_arch(args.arch)
        if spec.channels_last:
            model = model.to(memory_format=torch.channels_last)
        model.set_backbone_frozen(False)
        model.train()
        ema = ModelEMA(model, 0.999)
        opt, _ = build_optimizer(model, 2, head_lr=1e-4, backbone_lr=1e-5, weight_decay=0.01, fused=True)
        fwd = torch.compile(model) if args.compile else model
        aug = GPUAugment({}, dev, 0)
        for _ in range(3):
            rgb = torch.randint(0, 256, (args.micro, args.size, args.size, 3), dtype=torch.uint8, device=dev)
            masks = torch.randint(0, 256, (args.micro, args.in_chans - 3, args.size, args.size), dtype=torch.uint8,
                                  device=dev) if args.in_chans > 3 else None
            y = torch.randint(0, 5, (args.micro,), device=dev)
            r, m = aug(rgb_u8_to_float(rgb), masks_u8_to_float(masks, args.size))
            x = normalize_and_concat(r, m)
            if spec.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(x)
            corn_loss(lg, y, 5).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved()
        res.update(ok=peak <= (1.0 - args.margin) * total, peak_reserved_gib=peak / 2**30, total_gib=total / 2**30,
                   within_margin=peak <= (1.0 - args.margin) * total)
    except torch.cuda.OutOfMemoryError as e:
        res.update(ok=False, error="OOM", detail=str(e)[:200])
    except Exception as e:  # noqa: BLE001
        res.update(ok=False, error=repr(e)[:300])
    print("RESULT_JSON " + json.dumps(res), flush=True)
    return 0


def trial(args, arch: str, micro: int) -> dict:
    cmd = [sys.executable, __file__, "--worker", "--arch", arch, "--micro", str(micro), "--size", str(args.size),
           "--in-chans", str(args.in_chans), "--margin", str(args.margin)]
    cmd.append("--compile" if args.compile else "--no-compile")
    out = subprocess.run(cmd, capture_output=True, text=True)
    for ln in out.stdout.splitlines():
        if ln.startswith("RESULT_JSON "):
            return json.loads(ln[len("RESULT_JSON "):])
    return {"ok": False, "arch": arch, "micro": micro, "error": "worker crashed",
            "detail": (out.stderr or out.stdout)[-400:]}


def search(args, arch: str) -> dict:
    log = []
    lo, hi = 0, None
    m = args.start
    while m <= args.max:
        r = trial(args, arch, m)
        log.append(r)
        print(f"  [{arch}] micro={m:<4} ok={r['ok']} peak={r.get('peak_reserved_gib')} {r.get('error', '')}", flush=True)
        if r["ok"]:
            lo, m = m, m * 2
        else:
            hi = m
            break
    if hi is None:
        hi = args.max + 1
    while hi - lo > 2:
        mid = (lo + hi) // 2
        mid -= mid % 2
        mid = max(mid, lo + 1) if mid <= lo else mid
        r = trial(args, arch, mid)
        log.append(r)
        print(f"  [{arch}] micro={mid:<4} ok={r['ok']} peak={r.get('peak_reserved_gib')} {r.get('error', '')}", flush=True)
        if r["ok"]:
            lo = mid
        else:
            hi = mid
    return {"max_fit": lo, "trials": log}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", nargs="+", default=None)
    ap.add_argument("--out", default="batch_sizes.json")
    ap.add_argument("--effective-batch", type=int, default=None, help="default: optim.effective_batch of configs/train.yaml")
    ap.add_argument("--margin", type=float, default=0.10, help="fraction of VRAM kept free")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--in-chans", type=int, default=7)
    ap.add_argument("--start", type=int, default=4)
    ap.add_argument("--max", type=int, default=64)
    cg = ap.add_mutually_exclusive_group()
    cg.add_argument("--compile", dest="compile", action="store_true", default=True)
    cg.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arch")
    ap.add_argument("--micro", type=int)
    args = ap.parse_args(argv)
    if args.worker:
        return worker(args)

    from src.common.config import load_yaml
    from src.common.fileio import atomic_write_json
    from src.training.batch_sizes import largest_divisor_leq, recipe_table

    train_cfg = load_yaml("configs/train.yaml")
    eff = args.effective_batch or int(train_cfg["optim"]["effective_batch"])
    archs = args.archs or train_cfg["archs"]
    out: dict = {"effective_batch": eff, "vram_margin": args.margin, "compile": args.compile,
                 "in_chans": args.in_chans, "image_size": args.size, "archs": {}}
    recipes = {}
    for arch in archs:
        print(f"== {arch}")
        r = search(args, arch)
        fit = r["max_fit"]
        if fit < 1:
            print(f"!! {arch}: even micro-batch {args.start} does not fit")
            out["archs"][arch] = {"max_fit": 0, "micro_batch": None, "accum": None, "trials": r["trials"]}
            continue
        micro = largest_divisor_leq(eff, fit)
        out["archs"][arch] = {"max_fit": fit, "micro_batch": micro, "accum": eff // micro, "trials": r["trials"]}
        recipes[arch] = load_yaml(f"configs/archs/{arch}.yaml")["lr_recipe"]
        print(f"   -> max fit {fit}; micro {micro} x accum {eff // micro} = {eff}")
        atomic_write_json(args.out, out)
    atomic_write_json(args.out, out)
    info = {a: {"micro": v["micro_batch"], "accum": v["accum"]} for a, v in out["archs"].items() if v["micro_batch"]}
    print("\nLR / batch table for docs/METHODOLOGY.md:\n")
    print(recipe_table(recipes, info, eff))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

