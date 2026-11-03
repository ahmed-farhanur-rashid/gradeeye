# AGENTS.md — GradeEye redo run (read this first)

**This file is the durable state of the project.** It survives context compaction
and machine reboots. If you are an agent picking this up mid-run: read §1, §2
and §5, refresh §5 from disk, and continue. Do not re-derive anything that is
already measured — every number quoted here was read from disk.

- **Repo:** `/home/ahmed-farhanur-rashid/my-projects/gradeeye`
- **Goal:** redo the DR-grading experiment from segmentation onward on the new
  FGADR dataset; 3 balancing arms × 5 backbones × 3 channel variants × 4 LODO
  folds; deliver fully rewritten `docs/methodology.md`, `docs/results.md`,
  `docs/analysis/` by **Wed Sep 30 23:59** (hard stop on *new training*
  **Wed Sep 30 18:00**).
- **Owner:** user is offline and has delegated everything. Decide, don't ask,
  unless a decision would change the scientific claim.

---

## 1. If power died / after reboot — resume in one command

```bash
cd /home/ahmed-farhanur-rashid/my-projects/gradeeye && setsid nohup \
  bash scripts/runbook.sh > saved/logs/_runbook/runbook.log 2>&1 < /dev/null &
```

`scripts/runbook.sh` is a marker-driven state machine: every step writes a
marker in `saved/logs/_runbook/done/` and also skips work already on disk
(segmentation checkpoints, mask pools, training checkpoints, eval records,
matrix records). Re-running it never overwrites anything. Steps 10–15, 20, 30
are *soft*: a failure is logged and the runbook moves on instead of aborting.

`scripts/watchdog.sh` (the **project's** one; PID changes on every relaunch,
8191 after the 2026-09-28 03:14 restart) relaunches the
runbook every 300 s if it died and no worker is running. After a power outage
nothing starts by itself — the command above is the whole recovery procedure.

Status at any time:

```bash
bash scripts/runbook.sh --status          # steps, matrix failures, counts
cat saved/logs/_STATUS.txt                # one-line "what is running now"
tail -20 saved/logs/_runbook/runbook.log
tail -20 saved/logs/_runbook/20_matrix.log
```

While the matrix is running, do this loop every poll (~30 min). All three are
idempotent and incremental, and running them *during* the matrix means a power
cut costs at most the rows that arrived after the last pass:

```bash
bash scripts/_pvrun.sh -u scripts/phase3_analysis.py --stage all --allow-incomplete
bash scripts/_pvrun.sh -u scripts/mk_results_tables.py     # refreshes docs/results.md
bash scripts/_pvrun.sh -u scripts/prune_step_ckpts.py      # disk (see §9)
```

`--allow-incomplete` is what lets phase 3 run mid-matrix; without it the guard
in §4 refuses (that is the correct behaviour for the runbook's final step 30).

---

## 2. Environment and tooling hazards (learned the hard way)

- **Python:** invoke everything through `bash scripts/_pvrun.sh …` (it injects
  the venv site-packages and execs `/usr/bin/python3.12`). `.venv` lives in
  `../.venv` (python 3.12.14, torch 2.12.0+cu130).
- **GPU:** RTX 5070 Ti, 15.47 GiB usable. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  is exported by the runbook.
- **The shell tool kills your process group at 120 s.** Launch anything long as
  `setsid nohup CMD > LOG 2>&1 < /dev/null &` and then poll the log. The job
  survives even if the tool reports a timeout.
- **NEVER `pkill`/`pgrep -f` a pattern that appears in your own command line** —
  you will kill yourself (happened once, 09:19). Split the pattern:
  `grep -F "run""book"`.
- **NEVER edit a bash script while it is executing** — bash re-reads scripts at
  byte offsets and will resume in the wrong place. The runbook and watchdog have
  been running since 09:30: **do not edit `scripts/runbook.sh` or
  `scripts/watchdog.sh`.** Python files are safe to edit (loaded at startup,
  re-read on the next invocation).
- Only one training job runs at a time; a second one will OOM the 16 GB card.

---

## 3. Standing scientific rules (from `docs/todo.md` §0 — non-negotiable)

1. **Seed 42**, pre-registered. Seeds 43/44 only for Block C; `run_matrix`
   suffixes `run_name` with `_s<seed>` so they cannot collide with the seed-42
   checkpoint.
2. **Test surface is exactly** `data/splits/lodo_unbalanced/lodo_<source>_test_full.csv`
   (88,702 / 3,662 / 1,744 / 12,522). Never `data/test/*/manifest.csv` — it is
   re-weighted.
3. **Never delete an artifact without recording why.** The one documented
   exception is §9 below (rolling step checkpoints).
4. `saved/logs/eval_results.jsonl` and `saved/logs/matrix_results.jsonl` are
   **append-only**.
5. **Never quote a number you did not read from disk.** Estimates, memory of
   August, and "about" are forbidden in the deliverable docs.
6. August results live in `docs/results_pilot_2026-08.md` and
   `saved/_pilot_2026-08/`. They may be *compared with*, never *quoted as*,
   this run.
7. **FGADR licence** (`data/FGADR-Seg-set_Release/Readme.txt`): non-commercial
   research only, UAE hospitals / IIAI Abu Dhabi property, no publishing or
   distribution, mandatory citation Zhou, Wang, Huang, Cui, Shao,
   arXiv:2008.09772. Therefore: **never upload FGADR images or the
   `segmentation_pooled_*` pools to any public host.** Conservative default:
   keep 4ch/7ch checkpoints off public hosts too (open decision in `docs/todo.md` §9).

---

## 4. Design decisions that are already locked

| decision | value | where |
|---|---|---|
| segmentation pool representation | **soft** `uint8(prob*255)`, not 0.5-binarised (the U-Net over-predicts lesion area 4–251×) | `docs/methodology.md` §6.4, `generate_pools_multitask.py` docstring |
| pool gate | coverage **and** density are hard gate conditions | `runbook.sh` step 14 |
| seg train/test pools | 2,244 train (FGADR 1,658 + DDR 532 + IDRiD 54) / 436 test | §6 of methodology |
| variants | `baseline_3ch`, `four_ch_union` (RGB+1 fused), `seven_ch_lesions` (RGB+MA,HE,EX,SE) | `configs/variants/*.yaml` |
| arms | A = balanced manifests + default `1/√n` sampler; B = full + `1/√n`; C = full + `sampler: capped` (≤3×, nothing deleted) | `configs/variants/arm_c_capped_sampler.yaml` |
| schedule | phase1 5 epochs, phase2 20 epochs, `min_epochs 8`, `overfitting_patience 5` | `configs/models/*.yaml` |
| per-arch batch sizes | convnext 64/24, deit3 64/**16**, maxvit 32/**8**, swinv2 **4/4** | `docs/methodology.md` §4.5 table |
| swinv2 batch | measured: 9.92 GiB at bs4, OOM at bs≥6 → **4/4**, cannot be raised | `docs/todo.md` §10.1 |
| batch sizes are **not** uniform across archs and were **not** changed mid-run | pre-registered deviation; every headline claim is *within* one backbone | methodology §4.5 |
| threshold tuning | single additive bias on all CORN logits, grid **±2.0** step 0.01, **50/50 stratified split** (choose on fit half, report on eval half) | `docs/methodology.md` §5.4 |
| analysis guard | `phase3_analysis.py` **refuses** to run if any job in `scripts/matrix_jobs.py` has no record or failed, and clears `done/20_matrix` so the runbook retries the matrix; `run_matrix.py` exits **1** when any job failed | `scripts/phase3_analysis.py::matrix_gaps` |

**Never raise a batch size mid-run.** deit3 Block A is already on disk at bs16
(3ch, 4ch, 7ch); changing it would confound the §4 delta. Measured peaks for
every backbone are in `docs/todo.md` §10.1.

---

## 5. Current state — refresh this block from disk before acting

Snapshot command:

```bash
date '+%F %H:%M'; echo "records $(wc -l < saved/logs/matrix_results.jsonl)/92"; \
cat saved/logs/_STATUS.txt; ls -1 saved/logs/_runbook/done/; df -h . | tail -1
bash scripts/_pvrun.sh -c "
import json,collections
g=collections.defaultdict(list)
for l in open('saved/logs/matrix_results.jsonl'):
    r=json.loads(l); g[(r['block'],r['variant'],r['arch'])].append(r)
for k,v in sorted(g.items()):
    s=''.join(f' {x[\"fold\"][:4]}={x[\"metrics\"][\"qwk\"]:.4f}' for x in sorted(v,key=lambda z:z['fold']))
    print(f'{k[0]} {k[1]:16s} {k[2][:16]:16s} {len(v)}/4 {s if len(v)==4 else \"\"}')"
```

**Snapshot 2026-09-28 13:55 (Mon):**

> **TWO OUTAGES survived:** 02:23–03:10 and **≈12:59–13:49** (both recovered
> with `matrix_results.jsonl` intact; one half-trained job quarantined each
> time — `saved/_interrupted_2026-09-28/` and
> `saved/_interrupted_2026-09-28_outage2/`, reasons in `docs/todo.md` §10).

- relaunched **13:50** per §1: runbook PID **7382**, `run_matrix` PID **7397**,
  project watchdog PID **8359**, `prune_loop` PID **7556**, `refresh_loop`
  PID **7557**. The user's own `~/watchdog.sh` auto-restarted at boot (4 PIDs,
  armed) — **keep it** (§10 item 1).
- steps done: `00_smoke … 15_prune_pools`; step `20_matrix` running,
  `30_analysis` pending.
- **job list is 92 again** — ladder drop 1 was applied at 11:45 and **reversed
  at 14:50 on the owner's order** ("do not drop jobs unless absolutely
  needed"); the 8 swinv2 4ch/7ch jobs are back but re-banded to **priority 99
  (last)**. matrix **52/92 records, 0 failures**; free disk 95 GB; bands p19,
  p20, p39, p40, p50, p51, p59, p60 complete (8 bands → ConvNeXt-Tiny, DeiT3-
  Small and ConvNeXt-Small done in all three variants).
- running: **`A_3ch_swinv2_aptos` retraining from scratch** (band p69, started
  13:50, bs4) — measured cost before the outage was phase1 4.2 min/epoch +
  phase2 **16.6–16.9 min/epoch**, val QWK 0.6540 → 0.7888 by phase2 ep8.
- pending: **40 jobs** — p69 swinv2 3ch ×4, p79 maxvit 3ch ×4 (skip),
  p80 maxvit 4ch/7ch ×8, p95/96 Block C ×16, **p99 swinv2 4ch/7ch ×8 (last)**.

QWK-A (unweighted mean over the 4 folds), **Block A** unless noted:

| variant | arch | QWK-A | note |
|---|---|---:|---|
| 3ch | convnext_tiny | **0.6860** | August-trained arm-A checkpoints, re-evaluated |
| 4ch | convnext_tiny | **0.6863** | Δ **+0.0003** |
| 7ch | convnext_tiny | **0.6432** | Δ **−0.0428** (negative on 3/4 folds) |
| 3ch | deit3_small | **0.6529** | August checkpoints |
| 4ch | deit3_small | **0.6420** | Δ −0.0109 |
| 7ch | deit3_small | **0.5143** | Δ **−0.1386** — 7ch is far worse on DeiT3 (folds 0.7309/0.5377/0.4458/0.3430) |
| **B** 3ch | convnext_tiny | **0.7130** | arm B complete (0.8607/0.7759/0.7661/0.4491) → Δ vs arm A **+0.0270**, reproduces August's unbalanced gain, but macro-F1 is *lower* (0.4400 vs 0.4514) and Mild F1 0.0478 vs 0.0803 |
| **B** 3ch | deit3_small | **0.6576** | arm B deit3 complete (0.8628/0.6833/0.6284/0.4558) → Δ vs arm A **+0.0047**; macro-F1 **0.4494 vs 0.4345 (+0.0149)** — unlike ConvNeXt, unbalanced helps deit3 on both metrics |
| **C** 3ch | convnext_tiny | **0.7069** | arm C **complete** (0.8592/0.7535/0.7478/0.4671 aptos/ddr/mess/eyepacs) — the §6 findings **B1–B4** are now written in `docs/results.md`: C wins macro-F1 **0.4740** (A 0.4514, B 0.4400) and Mild F1 **0.1376** (A 0.0803, B 0.0478) while giving up only −0.0061 QWK-A to B |
| **C** 3ch | deit3_small | **0.6545** | arm C deit3 complete (0.8769/0.7111/0.6168/0.4130) → Δ vs A **+0.0016**, vs B −0.0031; macro-F1 **0.4548 is the highest of the three arms** (A 0.4345, B 0.4494) — cross-backbone check **B5** written into §6 |

Already written into `docs/results.md`: §1 notation, §2 3ch baseline (+CI),
§3.0–3.7 generated + findings C1–C3, §4 all 12 ConvNeXt-Tiny folds,
§5 (2 of 5 backbones), §6 generated arms table (A, B done, C pending),
§7 generated + T1–T4, §9 seeds marker, §10 generated + F1–F4, §11 pending
note, §12 Future Work. §8 segmentation. `threshold_tuning_new.json`,
`bootstrap_new.json`, `calibration_new.json` each hold **12 rows = Block A
× ConvNeXt-Tiny** (scope is documented in §3/§7; `stage_collect` filters
`block == "A"` so arm B can never collide with arm A on one file name).

---

## 6. What remains

`scripts/matrix_jobs.py` emits **92 jobs** sorted by priority band (swinv2 4ch/7ch
moved to priority **99**, last — see §6);
`run_matrix`
executes them in that order.

| band | jobs | state |
|---|---|---|
| p19 | A 3ch convnext_tiny ×4 | done (skip-train) |
| p20 | A 4ch/7ch convnext_tiny ×8 | **done** |
| p39 | A 3ch deit3 ×4 | done (skip-train) |
| p40 | A 4ch/7ch deit3 ×8 | **done** (all 8 train; 7ch QWK-A 0.5143) |
| p50 | B arm B: cn_t ×4 + deit3 ×4 | **done** (8/8; cn_t QWK-A 0.7130, deit3 0.6576 — 4 cn_t were skip-train) |
| p51 | B arm C: cn_t ×4 + deit3 ×4 | **done** (8/8; cn_t QWK-A 0.7069, deit3 0.6545) |
| p59/60 | A convnext_small ×12 (3ch / 4ch+7ch) | **done** (12/12, all train; 3ch 0.6398, 4ch 0.6269, 7ch 0.5764 — **worse than cn_t on every variant**) |
| p69 | A swinv2 3ch ×4 | **p69 running** (`A_3ch_swinv2_aptos` retraining @13:50 after outage 2) — all train, bs4; phase2 measured **16.8 min/epoch** → 4–6 h/job |
| p99 | A swinv2 4ch/7ch ×8 | **re-banded 14:50** (was p70; dropped 11:45, reversal on owner's order) — runs **last**, after Block C |
| p79/80 | A maxvit ×12 (4 skip-train 3ch / 8 train) | pending |
| p95/96 | C seeds 43/44: 3ch ×8 + 7ch ×8 | pending (all train) |

Skip-train is decided by `run_matrix.py:214` on
`checkpoint_dir/<run_name>_best.pt`; `saved/checkpoints/baseline_3ch/` holds
only `convnext_tiny`, `deit3_small_patch16_384`, `maxvit_tiny_tf_384`
(4 folds each) and `baseline_3ch_unbalanced/` only `convnext_tiny` (4), so
**16 of 92 jobs skip training**: A 3ch cn_t/deit3/maxvit (12) + B cn_t (4).
The other 76 train. Measured: balanced convnext_tiny ≈ **18 min**/job (4ch)
and ≈ **30 min** (7ch, it reads 4 pool files per image); deit3 ≈ 25–31 min
(A-block) and ~40 min (7ch messidor2, 15:58→16:40); unbalanced ≈ 70 min.
convnext_small and swinv2 costs are **not yet measured**.

**Ladder if the schedule slips** (`docs/todo.md` §5) — drop in this order:
1. swinv2 4ch/7ch → **applied 11:45, REVERSED 14:50 on the owner's order**
   ("do not drop jobs unless absolutely needed"); instead the 8 jobs were
   re-banded to **priority 99**, so they are now the *last* cells to run.
   Re-apply only if the projection is provably impossible. →
2. maxvit 4ch/7ch → 3. Block C seeds (p95/96) →
4. arm C deit3 (p51, already recorded) → 5. swinv2 entirely → 6. convnext_small.
To drop jobs, remove them from `scripts/matrix_jobs.py` — `phase3` derives its
completeness check from that same file, so deleting a job there is the *only*
sanctioned way to accept a gap.

> **Operational warning (read before touching the ladder):** the running
> `run_matrix.py` (started 09:48) imported `build_jobs()` **once** at startup.
> Editing `scripts/matrix_jobs.py` while it runs has **no effect** on the
> process. To apply a ladder drop or a reorder you must restart it, and the
> restart must happen *between* jobs:
>
> ```bash
> # 1. stop the runner AND its in-flight trainer (never kill only the runner —
> #    an orphaned `src.train` would OOM the next job)
> kill 128099            # run_matrix
> pkill -f "src.tr""ain" # any child trainer
> # 2. drop/reorder the jobs in scripts/matrix_jobs.py
> # 3. relaunch exactly as §1 does
> ```
>
> Cost: the in-flight job loses its progress (step checkpoints of an unfinished
> run are kept, but `run_matrix` does not resume them — it restarts the job).
> Restarting `run_matrix` does **not** re-run anything already recorded, because
> `execute()` skips ids present in `matrix_results.jsonl`.


After the matrix: `bash scripts/runbook.sh` runs step `30_analysis`
(`scripts/phase3_analysis.py --stage all`) → per-sample predictions
(`saved/logs/per_sample_new/`), bootstrap CIs, calibration, threshold tuning,
`docs/analysis/redo_summary.csv` + `docs/analysis/redo_tables.md`. Then
transcribe into `docs/results.md` §3, §6, §7, §9–§12.

---

## 7. File map

- `docs/todo.md` — the plan; **§10 is an append-only live run log** with every
  measured milestone and the two policy sections (§10.1 memory, §10.2 disk).
  Append to it; do not rewrite history.
- `docs/methodology.md` — rewritten this run; §4.5 batch-size table, §5.4
  threshold tuning, §6 segmentation, §10 FGADR licence.
- `docs/results.md` — the deliverable. §1/§2/§4/§5(partial)/§8 filled; the rest
  pending. Header status line must be updated whenever a section lands.
- `docs/analysis/` — `phase3` writes `redo_summary.csv` / `redo_tables.md` here
  (August's `analysis.*` and `results_summary.csv` must not be overwritten).
- `saved/logs/matrix_results.jsonl` — **the** source of truth for grading
  results (fields: `id, block, variant, arch, fold, seed, n_samples, metrics,
  confusion_matrix, checkpoint, wall_sec, …`).
- `saved/logs/eval_results.jsonl` — append-only, all eras.
- `saved/logs/per_sample_new/<variant>__<arch>__<fold>__s<seed>.json` —
  per-sample logits/probs/labels produced by `stage_collect`.
- `saved/logs/threshold_tuning_new.json`, `bootstrap_new.json`,
  `calibration_new.json` — phase3 outputs (all incremental, `if key in out:
  continue`).
- **`scripts/mk_results_tables.py`** — rewrites everything between
  `<!-- BEGIN gen:<name> -->` markers in `docs/results.md`
  (`bootstrap_cis`, `calibration`, `threshold`, `failure_modes`, `backbone`,
  `arms`, `seeds`) from `matrix_results.jsonl` + the phase3 JSONs. Run it
  after every phase-3 pass; **never hand-edit inside the markers**. A block
  whose data is missing prints `—`, never a mean over a partial subset.
- **`scripts/refresh_loop.sh`** — detached CPU-only loop: every 15 min runs
  `phase3 --stage summary --allow-incomplete` then `mk_results_tables.py`, so
  `docs/analysis/` and the generated tables track the matrix without touching
  the GPU (collect is deliberately excluded — an OOM beside a training job
  would make `run_matrix` halve a batch size).
- **`scripts/prune_loop.sh`** — detached, prunes step checkpoints every 10 min
  (AGENTS.md §9).
- `saved/logs/_runbook/` — step logs, `done/` markers, `matrix_failures.jsonl`,
  per-job `cfg/*.yaml`, `*_train.log`, `*_eval.log`.
- `data/processed/segmentation_pooled_{ma,he,ex,se,union}/` — 106,630 uint8
  PNGs each (8.8 GB per pool, 44 GB total). **Never upload.**

---

## 8. Rules for writing results

- Quote `saved/logs/matrix_results.jsonl` (or a phase3 JSON). State the id and
  the read time. Say "not yet recorded" for anything missing — never infer it.
- QWK-A = **unweighted mean over the four folds**; always print the per-fold
  values next to it, because the fold spread (0.44 → 0.83) is the finding.
- Distinguish *evaluated* numbers (test set) from *validated* (model selection
  is by validation QWK only).
- Never compare an August number to a this-run number as if they were the same
  experiment; the only sanctioned cross-era comparisons are the ones already
  qualified in `docs/results.md` §2 and §5 (checkpoint provenance).

---

## 9. Disk policy (the only sanctioned deletion)

`rolling_checkpoint_cleanup(keep_last_n=3)` keeps 4 files per finished job
(1.81 GB ConvNeXt, 1.42 GB DeiT3). 76 training jobs ≈ 129 GB against 99 GB
free — the run would have died of ENOSPC. `scripts/prune_step_ckpts.py`
therefore deletes `saved/checkpoints/**/<name>_step<N>.pt` **only when
`<name>_best.pt` exists beside it**, and logs to
`saved/logs/_runbook/prune_step_ckpts.log`. It never touches `best.pt`, the
epoch/train CSVs, or any step file whose run is unfinished.

```bash
bash scripts/_pvrun.sh -u scripts/prune_step_ckpts.py            # act
bash scripts/_pvrun.sh -u scripts/prune_step_ckpts.py --dry-run  # inspect
```

Run it whenever you check disk space (it freed 16.15 GB on the first pass;
steady state is ~0.45 GB per finished job).

---

## 10. Open risks / things to check on every poll

1. **A `watchdog.sh` the user runs from `$HOME` (4 PIDs, `bash watchdog.sh`,
   `WATCHDOG_SHUTDOWN_TOKEN` set → armed) powers the machine off if internet is
   lost.** The user has **explicitly confirmed it must stay**: it is their only
   software proxy for a power failure, and it exists to protect the machine —
   **never kill it, never argue about it again.** Practical consequences for us:
   (a) an internet drop ends the session abruptly, so treat every poll as if it
   were the last and keep §5/§10/`docs/todo.md` §10 current; (b) its
   `pgrep -f "src/train.py"` does **not** match this project's `-m src.train`
   cmdline, so it never SIGINTs our training; (c) after any such shutdown,
   resume with §1 — nothing else is needed.
2. **RAM is 30 GB total**, ~12–15 GB available; dataloader workers + a
   second process can push it. Never start a second training job.
3. **OOM retry** halves batch sizes twice (`run_matrix --oom-retries 2`); a
   backbone that still OOMs at the halved size fails the job and it lands in
   `matrix_failures.jsonl`.
4. **`phase3` completeness guard** (§4) means a single failed job blocks the
   analysis step until it is re-run or its job is removed from
   `scripts/matrix_jobs.py`.
5. The threshold grid (±2.0) must be re-run once more after the matrix so the
   last-arriving convnext_tiny rows get an entry:
   `bash scripts/_pvrun.sh -u scripts/phase3_analysis.py --stage all` (the
   runbook does this as step 30).

---

## 11. Definition of done

- [ ] `saved/logs/matrix_results.jsonl` has every id listed by
      `bash scripts/_pvrun.sh scripts/matrix_jobs.py --list`, 0 failures
      (or the ladder drops are recorded in `docs/todo.md` §10).
- [ ] Step `30_analysis` marked done; `docs/analysis/redo_{summary.csv,tables.md}`
      exist.
- [ ] `docs/results.md` §3, §6, §7, §9–§12 filled from those outputs; header
      status line says FINAL.
- [ ] `docs/results.md` §4/§5 show all five backbones or explicitly note the
      dropped ones.
- [ ] `docs/todo.md` §10 has a final row with the end-of-run snapshot.
- [ ] No FGADR-derived file has been uploaded anywhere.
