"""Terminal display for training runs (adapted from the pre-reset ``src/training/progress.py``).

Display-only: never touches training state, metrics, or files — ``train_log.csv`` stays the source of
truth. Fancy panels + a live step bar when stdout is a TTY; plain single-line events when stdout is
piped/redirected (so ``|& tee`` logs stay greppable). Non-TTY detection makes pytest output
deterministic (plain ``print``, no markup, no ANSI).
"""
from __future__ import annotations

import time

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn,
                           TimeRemainingColumn)
from rich.text import Text

console = Console()


def _hms(sec: float) -> str:
    sec = int(max(0.0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _hhmm(sec: float) -> str:
    """Compact ``X.Yh`` for the matrix ETA."""
    return f"{sec / 3600:.1f}h"


class RunUI:
    """Per-run terminal UI (grading 03–06 and segmenter 02) + matrix counter (cli)."""

    def __init__(self, tty: bool | None = None):
        self.tty = console.is_terminal if tty is None else bool(tty)
        self._prog: Progress | None = None
        self._task = None
        self._t0 = time.time()

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _say(self, plain: str, tty_text: Text | None = None, style: str = "") -> None:
        if self.tty:
            if tty_text is not None:
                console.print(tty_text)
            elif style:
                console.print(plain, style=style)
            else:
                console.print(plain)
        else:
            print(plain, flush=True)

    # ------------------------------------------------------------------ #
    # grading runs (03..06)
    # ------------------------------------------------------------------ #
    def run_header(self, *, stage: str, variant: str, arch: str, fold: str, seed: int, device: str,
                   bf16: bool, compile_on: bool, effective: int, micro: int, accum: int,
                   p1: int, p2: int, select_metric: str, n_train: int, n_val: int,
                   n_id: int, n_ood: int, masks: tuple = (), pilot: bool = False,
                   smoke: bool = False, profile: bool = False) -> None:
        tag = ("PILOT (val only)" if pilot else "SMOKE" if smoke else "PROFILE" if profile else "matrix")
        mask_s = "+".join(masks) if masks else "rgb"
        accel = " ".join(x for x in ("bf16" if bf16 else "", "compile" if compile_on else "") if x) or "fp32"
        if self.tty:
            title = Text()
            title.append("⚕  GRADEEYE", style="bold magenta")
            title.append("  ·  ", style="dim")
            title.append(f"{stage} {variant}", style="bold cyan")
            title.append("  ·  ", style="dim")
            title.append(arch, style="bold cyan")
            title.append("  ·  ", style="dim")
            title.append(fold, style="bold white")
            title.append("  ·  ", style="dim")
            title.append(f"seed {seed}", style="bold white")
            title.append("  ·  ", style="dim")
            title.append(str(device).upper(), style="bold green")
            title.append(f"  [{tag}]", style="dim")
            console.print()
            console.print(Panel(title, box=box.DOUBLE_EDGE, border_style="magenta", padding=(0, 2)))
            sub = Text()
            sub.append(f"batch effective {effective}", style="white")
            sub.append(f"  (micro {micro} × accum {accum})  ·  ", style="dim")
            sub.append(f"schedule {p1:,} + {p2:,} steps", style="white")
            sub.append("  ·  ", style="dim")
            sub.append(f"select val {select_metric}", style="white")
            sub.append("  ·  ", style="dim")
            sub.append(f"{accel}  ·  {mask_s}", style="white")
            console.print(f"  {sub}")
            console.print(f"  data train={n_train:,} val={n_val:,} id_test={n_id:,} ood_test={n_ood:,}",
                          style="dim")
        else:
            print(f"GRADEEYE run · stage={stage} variant={variant} arch={arch} fold={fold} seed={seed} "
                  f"device={device} [{tag}]", flush=True)
            print(f"  batch effective={effective} (micro {micro} x accum {accum}) · "
                  f"schedule p1={p1} p2={p2} steps · select=val {select_metric} · "
                  f"accel={accel} · input={mask_s}", flush=True)
            print(f"  data train={n_train} val={n_val} id_test={n_id} ood_test={n_ood}", flush=True)

    def phase_start(self, *, phase: int, n_steps: int, warmup: int, frozen: bool, head_lr: float,
                    backbone_lr: float | None, total_steps: int) -> None:
        name = "linear probe (head only)" if phase == 1 else "full fine-tune"
        if self.tty:
            info = Text()
            info.append(f"Phase {phase}/2", style="bold white")
            info.append("  ·  ", style="dim")
            info.append(name, style="bold cyan")
            info.append("  ·  ", style="dim")
            info.append(f"{n_steps:,} steps", style="white")
            info.append("  ·  ", style="dim")
            info.append(f"warmup {warmup:,}", style="white")
            info.append("  ·  ", style="dim")
            if frozen:
                info.append("backbone frozen", style="bold yellow")
            else:
                info.append(f"head_lr {head_lr:.2e} · backbone_lr {backbone_lr:.2e}", style="white")
            console.print()
            console.print(Panel(info, box=box.HEAVY, border_style="blue", padding=(0, 2)))
            if self._prog is None:
                self._prog = Progress(
                    SpinnerColumn("dots", style="cyan"),
                    TextColumn("[bold]{task.description}"),
                    BarColumn(bar_width=32, complete_style="cyan", finished_style="green"),
                    TextColumn("{task.completed}/{task.total}"),
                    TimeElapsedColumn(),
                    TextColumn("eta", style="dim"),
                    TimeRemainingColumn(),
                    TextColumn("{task.fields[status]}", style="yellow"),
                    console=console, transient=True, auto_refresh=True, refresh_per_second=8)
                self._prog.start()
                self._task = self._prog.add_task(f"phase {phase}/2 {name}", total=total_steps, status="")
            else:
                self._prog.update(self._task, description=f"phase {phase}/2 {name}", status="")
        else:
            extra = " · backbone frozen" if frozen else (
                f" · head_lr {head_lr:.2e} backbone_lr {backbone_lr:.2e}" if backbone_lr is not None else "")
            print(f"== phase {phase}/2 · {name} · {n_steps} steps · warmup {warmup}{extra}", flush=True)
            if self._prog is None:
                self._prog = None  # plain mode: no bar

    def on_step(self, step: int) -> None:
        if self._prog is not None and self._task is not None:
            self._prog.update(self._task, completed=step, refresh=False)

    def on_eval(self, *, step: int, total: int, phase: int, qwk: float, qwk_src: float,
                macro_f1: float, improved: bool, best: dict, elapsed: float) -> None:
        star = " ★" if improved else ""
        best_s = f"best {best['qwk']:.4f}@{best['step']:,}"
        core = (f"step {step:,}/{total:,} · phase {phase} · val QWK {qwk:.4f}{star}"
                f" · srcQWK {qwk_src:.4f} · F1 {macro_f1:.3f} · {best_s} · {_hms(elapsed)}")
        if self.tty:
            if self._prog is not None and self._task is not None:
                self._prog.update(self._task, completed=step, status=f"val {qwk:.4f}{star}", refresh=False)
            console.print(f"  [eval] {core}", style="bold green" if improved else "")
        else:
            print(f"[eval] {core}", flush=True)

    def early_stop(self, *, patience: int, best: dict, elapsed: float) -> None:
        core = (f"early stop · no improvement for {patience} evals · "
                f"best val QWK {best['qwk']:.4f} @ step {best['step']:,} · {_hms(elapsed)}")
        self._say(f"[end] {core}", style="bold yellow")

    def finish(self, *, natural_end: str, best: dict, wall: float) -> None:
        self.shutdown()
        core = (f"run ended: {natural_end} · best val QWK {best['qwk']:.4f} @ step {best['step']:,} "
                f"(phase {best['phase']}) · wall {_hms(wall)}")
        style = "bold red" if natural_end == "early_stop" else "bold green"
        self._say(f"[end] {core}", style=style)

    def summary(self, *, stage: str, arch: str, fold: str, seed: int, natural_end: str, best: dict,
                wall: float, val_qwk: float, id_qwk: float, ood_qwk: float,
                select_metric: str) -> None:
        gap = id_qwk - ood_qwk
        if self.tty:
            head = Text()
            head.append("✓ run complete", style="bold green")
            head.append("  ·  ", style="dim")
            head.append(f"{stage} {arch} {fold} seed {seed}", style="bold cyan")
            console.print()
            console.print(Panel(head, box=box.DOUBLE_EDGE, border_style="green", padding=(0, 2)))
            console.print(f"  natural_end={natural_end} · best val QWK {best['qwk']:.4f} @ step "
                          f"{best['step']:,} · wall {_hms(wall)}")
            console.print(f"  id_test QWK {id_qwk:.4f} · ood_test QWK {ood_qwk:.4f} · "
                          f"id−ood gap {gap:+.4f}  (select=val {select_metric}; tests evaluated once, "
                          f"never used for selection)", style="dim")
            console.print()
        else:
            print(f"[done] {stage} {arch} {fold} seed {seed} · natural_end={natural_end} · "
                  f"best val QWK {best['qwk']:.4f} @ step {best['step']:,} · wall {_hms(wall)}", flush=True)
            print(f"[done] id_test QWK {id_qwk:.4f} · ood_test QWK {ood_qwk:.4f} · id-ood gap {gap:+.4f} "
                  f"(select=val {select_metric}; tests evaluated once, never used for selection)", flush=True)

    def shutdown(self) -> None:
        if self._prog is not None:
            self._prog.stop()
            self._prog = None
            self._task = None

    # ------------------------------------------------------------------ #
    # matrix counter (cli)
    # ------------------------------------------------------------------ #
    def matrix_progress(self, done: int, total: int, elapsed: float, failures: int = 0) -> None:
        if done <= 0 or total <= 0:
            return
        eta = (elapsed / done) * (total - done)
        line = (f"matrix {done}/{total} runs · elapsed {_hhmm(elapsed)} · "
                f"ETA {_hhmm(eta)} remaining"
                + (f" · {failures} failed" if failures else ""))
        self._say(f"[matrix] {line}", style="green" if not failures else "yellow")

    # ------------------------------------------------------------------ #
    # segmenter runs (02)
    # ------------------------------------------------------------------ #
    def seg_header(self, *, datasets: tuple, size: int, enhance: str, batch: int, epochs: int,
                   patience: int, encoder: str, device: str, n_train: int, n_val: int,
                   n_test: int, ema: bool, smoke: bool = False) -> None:
        tag = "SMOKE" if smoke else "seg"
        if self.tty:
            title = Text()
            title.append("⚕  GRADEEYE", style="bold magenta")
            title.append("  ·  ", style="dim")
            title.append("segmentation U-Net", style="bold cyan")
            title.append("  ·  ", style="dim")
            title.append("+".join(datasets), style="bold white")
            title.append(f"  [{tag}]", style="dim")
            console.print()
            console.print(Panel(title, box=box.DOUBLE_EDGE, border_style="magenta", padding=(0, 2)))
            console.print(f"  encoder={encoder} size={size} enhance={enhance} batch={batch} · "
                          f"epochs={epochs} patience={patience} · "
                          f"{'ema' if ema else 'no-ema'} · {device.upper()}")
            console.print(f"  splits train={n_train:,} val={n_val:,} test={n_test:,}", style="dim")
        else:
            print(f"GRADEEYE seg · datasets={','.join(datasets)} size={size} enhance={enhance} "
                  f"batch={batch} epochs={epochs} patience={patience} encoder={encoder} "
                  f"ema={int(ema)} device={device} [{tag}]", flush=True)
            print(f"  splits train={n_train} val={n_val} test={n_test}", flush=True)

    def seg_epoch(self, *, ep: int, epochs: int, loss: float, mean_dice: float, per_head: dict,
                  best_dice: float, improved: bool, elapsed: float) -> None:
        star = " ★" if improved else ""
        heads = " ".join(f"{h} {d:.3f}" for h, d in per_head.items())
        core = (f"epoch {ep}/{epochs} · loss {loss:.4f} · val meanDice {mean_dice:.4f}{star} "
                f"(best {best_dice:.4f}) · {heads} · {_hms(elapsed)}")
        if self.tty:
            console.print(f"  [seg] {core}", style="bold green" if improved else "")
        else:
            print(f"[seg] {core}", flush=True)

    def seg_finish(self, *, natural_end: str, best: dict, epochs_run: int, wall: float,
                   val_dice: float, test_dice: float) -> None:
        core = (f"seg ended: {natural_end} · best val meanDice {best['dice']:.4f} @ epoch "
                f"{best['epoch']} · epochs_run {epochs_run} · wall {_hms(wall)}")
        style = "bold red" if natural_end == "early_stop" else "bold green"
        self._say(f"[seg] {core}", style=style)
        self._say(f"[seg] final val meanDice {val_dice:.4f} · test meanDice {test_dice:.4f}",
                  style="dim")
