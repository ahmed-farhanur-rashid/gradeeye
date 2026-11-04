"""Phase B orchestration: records -> pre-decoded cache -> duplicate report -> splits -> LODO folds.

All entry points take the resolved ``configs/data.yaml`` dict. ``scripts/00_preprocess.py``
is a thin argparse wrapper around these functions.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common.fileio import atomic_write_json, atomic_write_text, sha256_file
from src.data import cache as C
from src.data.dupes import UnionFind, distance_histogram, hamming_pairs
from src.data.imaging import crop_square_resize, phash256
from src.data.registry import (ALL_DATASETS, EXTRA_DATASETS, HASH_ONLY_DATASETS, LODO_DATASETS,
                               format_mapping_table, load_records)
from src.data.splits import (SPLITS, class_counts, corn_threshold_table, dataset_rng,
                             grouped_stratified_split, max_stratification_error, split_report,
                             stratified_subsample)

GIB = 2 ** 30


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def out_paths(cfg: dict) -> dict[str, Path]:
    root = Path(cfg["out_root"])
    return {"root": root, "png": root / "png", "cache": root / "cache", "manifests": root / "manifests",
            "folds": root / "folds", "reports": root / "reports", "balanced": root / "balanced"}


def png_rel_path(cfg: dict, ds: str, image_id: str) -> str:
    return str(out_paths(cfg)["png"] / ds / f"{image_id}.png")


# --------------------------------------------------------------------------- #
# stage 1: records
# --------------------------------------------------------------------------- #
def active_datasets(cfg: dict, only: list[str] | None = None) -> list[str]:
    names = list(cfg["datasets"]) + list(cfg.get("extra_datasets", [])) + list(cfg.get("hash_only_datasets", []))
    if only:
        names = [n for n in names if n in only]
    for n in names:
        if n not in ALL_DATASETS:
            raise ValueError(f"unknown dataset {n!r}")
    return names


def stage_records(cfg: dict, only: list[str] | None = None, verbose: bool = True):
    """Read every raw dataset. Rows are sorted by image_id so ``cache_row`` is reproducible."""
    records, infos = {}, {}
    opts = {k: cfg.get(k) for k in ("messidor2_group", "ddr_group_from_filename") if k in cfg}
    for ds in active_datasets(cfg, only):
        df, info = load_records(ds, cfg["raw_root"], opts)
        df = df.sort_values("image_id", kind="stable").reset_index(drop=True)
        records[ds], infos[ds] = df, info
    if verbose:
        print(format_mapping_table(infos))
        print()
        for ds, df in records.items():
            cc = class_counts(df["label"].clip(lower=0).to_numpy())
            print(f"[{ds}] n={len(df)}  class counts (0..4) = {cc.tolist()}"
                  + ("  (labels unused)" if ds in HASH_ONLY_DATASETS else ""))
        m2 = records.get("messidor2")
        if m2 is not None and m2["group_key"].notna().any():
            gs = m2.groupby("group_key").size()
            print(f"[messidor2] eye-pair check: {len(m2)} images in {len(gs)} acquisition-date groups "
                  f"(largest {gs.max()}, median {int(gs.median())}). No patient/eye-pair id is shipped; images of one "
                  "date are kept together (conservative). Odd group sizes: "
                  f"{int((gs % 2 == 1).sum())} groups (pairs would be even => some exams are missing an eye or "
                  "the date does not identify the exam).")
    return records, infos


# --------------------------------------------------------------------------- #
# stage 2: cache (decode once, never again)
# --------------------------------------------------------------------------- #
_W: dict = {}


def _init_worker(size, thresh, mode, png_level):
    cv2.setNumThreads(1)
    _W.update(size=size, thresh=thresh, mode=mode, level=png_level, rgb={}, ph={})


def _worker_open(ds, rgb_p, ph_p):
    if ds not in _W["rgb"]:
        _W["rgb"][ds] = np.load(rgb_p, mmap_mode="r+")
        _W["ph"][ds] = np.load(ph_p, mmap_mode="r+")


def _decode_one(task):
    ds, rgb_p, ph_p, row, raw, png = task
    try:
        _worker_open(ds, rgb_p, ph_p)
        img = cv2.imread(raw, cv2.IMREAD_COLOR)
        if img is None:
            return row, 2, False, "unreadable"
        out_bgr, bbox = crop_square_resize(img, _W["size"], _W["thresh"], _W["mode"])
        fallback = bbox == (0, 0, img.shape[1], img.shape[0])
        rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        _W["rgb"][ds][row] = rgb
        _W["ph"][ds][row] = phash256(rgb)
        if png:
            cv2.imwrite(png, out_bgr, [cv2.IMWRITE_PNG_COMPRESSION, _W["level"]])
        return row, 1, bool(fallback), ""
    except Exception as e:  # noqa: BLE001 - one bad image must not kill a 100k-image job
        return row, 2, False, repr(e)


def estimate_sizes(cfg: dict, records: dict[str, pd.DataFrame], n_sample: int = 6) -> dict:
    """Cache bytes (exact) and PNG bytes (measured on a few images per dataset)."""
    size = int(cfg["image_size"])
    rows, tot_cache, tot_png = [], 0, 0
    rng = np.random.default_rng(0)
    for ds, df in records.items():
        cache_b = C.estimate_cache_bytes(len(df), size) + len(df) * 33
        png_b = 0
        per = None
        if cfg.get("write_png", False) and ds not in HASH_ONLY_DATASETS:
            sel = rng.choice(len(df), size=min(n_sample, len(df)), replace=False)
            sizes = []
            for i in sel:
                img = cv2.imread(df.loc[int(i), "raw_path"], cv2.IMREAD_COLOR)
                if img is None:
                    continue
                out, _ = crop_square_resize(img, size, cfg["crop_thresh_ratio"], cfg["square_mode"])
                ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, int(cfg.get("png_compression", 3))])
                if ok:
                    sizes.append(len(buf))
            if sizes:
                per = float(np.mean(sizes))
                png_b = int(per * len(df))
        tot_cache += cache_b
        tot_png += png_b
        rows.append({"dataset": ds, "n": len(df), "cache_GiB": cache_b / GIB, "png_GiB": png_b / GIB,
                     "png_bytes_per_img(sampled)": per})
    return {"rows": rows, "cache_bytes": tot_cache, "png_bytes": tot_png}


def print_estimate(est: dict, out_root: Path) -> int:
    out_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_root).free
    print("\nESTIMATED OUTPUT SIZE")
    print(f"{'dataset':<12}{'images':>9}{'cache GiB':>12}{'png GiB (est)':>16}")
    for r in est["rows"]:
        print(f"{r['dataset']:<12}{r['n']:>9}{r['cache_GiB']:>12.2f}{r['png_GiB']:>16.2f}")
    need = est["cache_bytes"] + est["png_bytes"]
    print(f"{'TOTAL':<12}{'':>9}{est['cache_bytes'] / GIB:>12.2f}{est['png_bytes'] / GIB:>16.2f}")
    print(f"needed ~{need / GIB:.1f} GiB   free on {out_root}: {free / GIB:.1f} GiB")
    print("(PNG size is extrapolated from a handful of images per dataset - unverified; "
          "the cache size is exact.)")
    return free


def stage_cache(cfg: dict, records: dict[str, pd.DataFrame], *, workers: int, yes: bool,
                force: bool = False, ignore_disk_check: bool = False) -> dict[str, dict]:
    P = out_paths(cfg)
    size = int(cfg["image_size"])
    todo = {}
    for ds, df in records.items():
        meta = C.read_meta(P["cache"], ds)
        ids_h = C.ids_hash(df["image_id"].tolist())
        params = {"image_size": size, "square_mode": cfg["square_mode"], "crop_thresh_ratio": cfg["crop_thresh_ratio"]}
        if meta and meta.get("complete") and meta.get("ids_sha256") == ids_h and meta.get("params") == params and not force:
            print(f"[cache] {ds}: complete ({meta['n_ok']}/{meta['n']} ok) - skip")
            continue
        if meta and (meta.get("ids_sha256") != ids_h or meta.get("params") != params) and not force:
            raise RuntimeError(f"[cache] {ds}: existing cache was built with different ids/params; "
                               "re-run with --force-cache after review (this rebuilds it).")
        todo[ds] = (df, ids_h, params)
    if not todo:
        return {ds: C.read_meta(P["cache"], ds) for ds in records}

    est = estimate_sizes(cfg, {ds: v[0] for ds, v in todo.items()})
    free = print_estimate(est, P["root"])
    need = est["cache_bytes"] + est["png_bytes"]
    if not yes:
        print("\n>> NOT writing anything: re-run with --yes to proceed.")
        raise SystemExit(3)
    if need * 1.05 > free and not ignore_disk_check:
        print(f"\n>> ABORT: needs ~{need / GIB:.1f} GiB but only {free / GIB:.1f} GiB are free "
              "(use --ignore-disk-check to override, or lower image_size / set write_png=false).")
        raise SystemExit(4)

    metas = {}
    for ds, (df, ids_h, params) in todo.items():
        n = len(df)
        P["cache"].mkdir(parents=True, exist_ok=True)
        resume = not force
        rgb = C.open_or_create(C.rgb_path(P["cache"], ds), (n, size, size, 3), np.uint8, resume=resume)
        ph = C.open_or_create(C.phash_path(P["cache"], ds), (n, 32), np.uint8, resume=resume)
        st = C.open_or_create(C.status_path(P["cache"], ds), (n,), np.uint8, resume=resume)
        if force:
            st[:] = 0
        rgb.flush(); ph.flush(); st.flush()
        del rgb, ph
        write_png = bool(cfg.get("write_png", False)) and ds not in HASH_ONLY_DATASETS
        if write_png:
            (P["png"] / ds).mkdir(parents=True, exist_ok=True)
        C.write_index(P["cache"], ds, df["image_id"].tolist())

        pending = np.flatnonzero(np.asarray(st) != 1)
        print(f"[cache] {ds}: {n} rows, {len(pending)} pending, workers={workers}")
        n_fallback, errs = 0, []
        chunk = int(cfg.get("chunk", 1024))
        t0 = time.time()
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(size, cfg["crop_thresh_ratio"], cfg["square_mode"],
                                int(cfg.get("png_compression", 3)))) as pool:
            for s in range(0, len(pending), chunk):
                rows = pending[s:s + chunk]
                tasks = [(ds, str(C.rgb_path(P["cache"], ds)), str(C.phash_path(P["cache"], ds)), int(r),
                          df.loc[int(r), "raw_path"],
                          png_rel_path(cfg, ds, df.loc[int(r), "image_id"]) if write_png else None) for r in rows]
                res = list(pool.imap_unordered(_decode_one, tasks, chunksize=4))
                # durability BEFORE the status flag: workers wrote via their own mmaps
                C.fsync_path(C.rgb_path(P["cache"], ds))
                C.fsync_path(C.phash_path(P["cache"], ds))
                for r, status, fb, err in res:
                    st[r] = status
                    n_fallback += int(fb)
                    if status != 1 and len(errs) < 20:
                        errs.append((df.loc[r, "image_id"], err))
                st.flush()
                C.fsync_path(C.status_path(P["cache"], ds))
                done = s + len(rows)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"    {done}/{len(pending)}  {rate:.1f} img/s", flush=True)
        status = np.asarray(st)
        n_ok, n_fail = int((status == 1).sum()), int((status == 2).sum())
        meta = {"dataset": ds, "n": n, "n_ok": n_ok, "n_failed": n_fail, "complete": n_fail == 0 and n_ok == n,
                "ids_sha256": ids_h, "params": params, "png_written": write_png,
                "crop_fallback_this_run": n_fallback, "first_errors": errs}
        atomic_write_json(C.meta_path(P["cache"], ds), meta)
        metas[ds] = meta
        print(f"[cache] {ds}: ok={n_ok} failed={n_fail} crop-fallback(full image used)={n_fallback}")
        if n_fail:
            print(f"    WARNING: {n_fail} images failed to decode; they are dropped from the manifests. "
                  f"first errors: {errs[:3]}")
    return metas


def cache_ok_mask(cfg: dict, ds: str, n: int) -> np.ndarray:
    P = out_paths(cfg)
    st = np.load(C.status_path(P["cache"], ds), mmap_mode="r")
    if len(st) != n:
        raise RuntimeError(f"{ds}: status length {len(st)} != records {n}; cache is stale")
    return np.asarray(st) == 1


# --------------------------------------------------------------------------- #
# stage 3: duplicate report
# --------------------------------------------------------------------------- #
def stage_dups(cfg: dict, records: dict[str, pd.DataFrame]) -> pd.DataFrame:
    P = out_paths(cfg)
    P["reports"].mkdir(parents=True, exist_ok=True)
    dcfg = cfg.get("phash", {})
    thr = int(dcfg.get("threshold", 8))
    report_ts = sorted(set(int(t) for t in dcfg.get("report_thresholds", [0, 2, 4, 8, 12, 16])) | {thr})

    parts, owner = [], []
    for ds, df in records.items():
        ok = cache_ok_mask(cfg, ds, len(df))
        ph = np.load(C.phash_path(P["cache"], ds), mmap_mode="r")
        rows = np.flatnonzero(ok)
        parts.append(np.asarray(ph[rows]))
        owner.append(pd.DataFrame({"ds": ds, "row": rows, "image_id": df.loc[rows, "image_id"].to_numpy(),
                                   "raw_path": df.loc[rows, "raw_path"].to_numpy()}))
    packed = np.concatenate(parts, axis=0)
    own = pd.concat(owner, ignore_index=True)
    print(f"[dups] fingerprinting {len(own)} images across {len(records)} datasets "
          f"(incl. segmentation sets: {[d for d in records if d in EXTRA_DATASETS + HASH_ONLY_DATASETS]})")

    truncated = False
    try:
        pairs = hamming_pairs(packed, max(report_ts), chunk=int(dcfg.get("chunk", 1024)),
                              device=dcfg.get("device", "cpu"), max_pairs=int(dcfg.get("max_pairs", 5_000_000)))
    except RuntimeError as e:
        print(f"[dups] WARNING: histogram thresholds too lenient ({e}); recomputing at threshold {thr} only")
        truncated = True
        pairs = hamming_pairs(packed, thr, chunk=int(dcfg.get("chunk", 1024)),
                              device=dcfg.get("device", "cpu"), max_pairs=int(dcfg.get("max_pairs", 5_000_000)))
    ds_arr = own["ds"].to_numpy()
    same = ds_arr[pairs[:, 0]] == ds_arr[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
    hist = distance_histogram(pairs, [t for t in report_ts if t <= (thr if truncated else max(report_ts))], same) \
        if len(pairs) else {}
    print("[dups] pairs with Hamming <= t (of 256 bits):")
    for t, v in hist.items():
        print(f"       t={t:>3}: within-dataset={v['within']:>7}  cross-dataset={v['cross']:>7}")

    sel = pairs[pairs[:, 2] <= thr] if len(pairs) else pairs
    dfp = pd.DataFrame({
        "ds_a": ds_arr[sel[:, 0]], "id_a": own["image_id"].to_numpy()[sel[:, 0]],
        "ds_b": ds_arr[sel[:, 1]], "id_b": own["image_id"].to_numpy()[sel[:, 1]],
        "dist": sel[:, 2]})
    dfp["kind"] = np.where(dfp["ds_a"] == dfp["ds_b"], "within", "cross")
    dfp.to_csv(P["reports"] / "dup_pairs.csv", index=False)

    # eyeball sample: closest cross pairs and the most distant accepted pairs (threshold sanity)
    samp = []
    if len(sel):
        order = np.argsort(sel[:, 2], kind="stable")
        picks = list(order[:50]) + list(order[-50:])
        for k in picks:
            i, j, d = sel[k]
            samp.append({"dist": int(d), "a": own.loc[i, "raw_path"], "b": own.loc[j, "raw_path"],
                         "ds_a": own.loc[i, "ds"], "ds_b": own.loc[j, "ds"]})
    pd.DataFrame(samp).to_csv(P["reports"] / "dup_sample_pairs.csv", index=False)
    atomic_write_json(P["reports"] / "dup_report.json", {
        "threshold": thr, "n_images": int(len(own)), "histogram": hist, "histogram_truncated": truncated,
        "n_pairs_selected": int(len(dfp)),
        "n_within": int((dfp["kind"] == "within").sum()), "n_cross": int((dfp["kind"] == "cross").sum()),
        "note": "UNVERIFIED threshold: inspect dup_sample_pairs.csv (closest and most distant accepted pairs) "
                "before trusting it. Rotation/flip duplicates are not detected."})
    print(f"[dups] threshold {thr}: {len(dfp)} pairs ({(dfp['kind'] == 'within').sum()} within, "
          f"{(dfp['kind'] == 'cross').sum()} cross) -> {P['reports'] / 'dup_pairs.csv'}")
    return dfp


# --------------------------------------------------------------------------- #
# stage 4: splits + manifests + LODO folds
# --------------------------------------------------------------------------- #
MANIFEST_COLS = ["image_id", "source", "label", "patient_id", "path", "cache_row"]


def build_dataset_manifest(cfg: dict, ds: str, df: pd.DataFrame, ok: np.ndarray, dups: pd.DataFrame) -> pd.DataFrame:
    """Add cache_row, path, dup groups and the ONE 80/10/10 split for a dataset."""
    df = df.copy()
    df["cache_row"] = np.arange(len(df))
    df = df[ok].reset_index(drop=True)
    df["path"] = [png_rel_path(cfg, ds, i) for i in df["image_id"]]

    pos = {iid: k for k, iid in enumerate(df["image_id"])}
    uf = UnionFind(len(df))
    # (1) patient / exam groups
    gk = df["group_key"]
    first: dict[str, int] = {}
    for k, g in enumerate(gk):
        if isinstance(g, str):
            if g in first:
                uf.union(first[g], k)
            else:
                first[g] = k
    # (2) within-dataset perceptual duplicates
    w = dups[(dups["kind"] == "within") & (dups["ds_a"] == ds)] if len(dups) else dups
    for a, b in zip(w["id_a"], w["id_b"]):
        if a in pos and b in pos:
            uf.union(pos[a], pos[b])
    root = uf.labels()
    df["split_group"] = [f"{ds}_g{r}" for r in root]
    sizes = pd.Series(root).map(pd.Series(root).value_counts()).to_numpy()
    df["in_dup_or_patient_group"] = sizes > 1

    n_cross = np.zeros(len(df), dtype=int)
    cr = dups[(dups["kind"] == "cross")] if len(dups) else dups
    for dsa, ia, dsb, ib in zip(cr["ds_a"], cr["id_a"], cr["ds_b"], cr["id_b"]):
        if dsa == ds and ia in pos:
            n_cross[pos[ia]] += 1
        if dsb == ds and ib in pos:
            n_cross[pos[ib]] += 1
    df["n_cross_dups"] = n_cross

    if ds in EXTRA_DATASETS or ds in HASH_ONLY_DATASETS:
        df["split"] = "extra"
    else:
        rng = dataset_rng(int(cfg["split_seed"]), ds)
        idx = grouped_stratified_split(df["label"].to_numpy(), df["split_group"].to_numpy(),
                                       tuple(cfg["split_fractions"]), rng)
        df["split"] = [SPLITS[i] for i in idx]
    return df


def _print_split_tables(ds: str, df: pd.DataFrame, fractions) -> dict:
    idx = df["split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy()
    rep = split_report(df["label"].to_numpy(), idx)
    err = max_stratification_error(df["label"].to_numpy(), idx, tuple(fractions))
    n_groups = df["split_group"].nunique()
    print(f"[{ds}] n={len(df)} groups={n_groups} (rows in multi-image groups: {int(df['in_dup_or_patient_group'].sum())})"
          f"  max stratification error={err:.4f}")
    print(rep.to_string(index=False))
    return {"max_stratification_error": err, "n_groups": int(n_groups)}


def stage_splits(cfg: dict, records: dict[str, pd.DataFrame], dups: pd.DataFrame) -> dict:
    P = out_paths(cfg)
    P["manifests"].mkdir(parents=True, exist_ok=True)
    P["reports"].mkdir(parents=True, exist_ok=True)
    manifests, stats = {}, {}
    for ds, df in records.items():
        if ds in HASH_ONLY_DATASETS:
            continue
        ok = cache_ok_mask(cfg, ds, len(df))
        if (~ok).any():
            print(f"[{ds}] dropping {int((~ok).sum())} images that failed to decode")
        m = build_dataset_manifest(cfg, ds, df, ok, dups)
        m.to_csv(P["manifests"] / f"{ds}.csv", index=False)
        manifests[ds] = m
        if ds in LODO_DATASETS:
            stats[ds] = _print_split_tables(ds, m, cfg["split_fractions"])
        print(f"[{ds}] per-CORN-threshold ratios (whole dataset):")
        print(corn_threshold_table(m["label"].to_numpy()).to_string(index=False))
    stats["folds"] = build_folds(cfg, manifests, dups)
    atomic_write_json(P["reports"] / "split_report.json", {"split_seed": cfg["split_seed"],
                      "fractions": cfg["split_fractions"], "datasets": stats})
    return manifests


def _dup_exclusions(manifests: dict[str, pd.DataFrame], dups: pd.DataFrame, fold: str, pool: list[str],
                    policy: str) -> dict[str, set[str]]:
    """Image ids to drop per (non-held-out) dataset for fold ``fold``. See configs/data.yaml."""
    drop_train: dict[str, set[str]] = {d: set() for d in manifests}
    drop_eval: dict[str, set[str]] = {d: set() for d in manifests}
    if policy == "flag_only" or not len(dups):
        return {"train": drop_train, "eval": drop_eval}
    cr = dups[dups["kind"] == "cross"]
    for dsa, ia, dsb, ib in zip(cr["ds_a"], cr["id_a"], cr["ds_b"], cr["id_b"]):
        if dsb == fold and dsa in manifests:
            drop_train[dsa].add(ia)
            if policy == "exclude_all":
                drop_eval[dsa].add(ia)
        elif dsa == fold and dsb in manifests:
            drop_train[dsb].add(ib)
            if policy == "exclude_all":
                drop_eval[dsb].add(ib)
    if policy == "exclude_all":
        # duplicates straddling train vs val/id_test between two POOL datasets leak labels into the eval part
        rank = {"train": 0, "val": 1, "test": 2}
        look = {d: dict(zip(manifests[d]["image_id"], manifests[d]["split"])) for d in pool}
        for dsa, ia, dsb, ib in zip(cr["ds_a"], cr["id_a"], cr["ds_b"], cr["id_b"]):
            if dsa in pool and dsb in pool and ia in look[dsa] and ib in look[dsb]:
                ra, rb = rank[look[dsa][ia]], rank[look[dsb][ib]]
                if ra > rb:
                    drop_eval[dsa].add(ia)
                elif rb > ra:
                    drop_eval[dsb].add(ib)
    return {"train": drop_train, "eval": drop_eval}


def build_folds(cfg: dict, manifests: dict[str, pd.DataFrame], dups: pd.DataFrame) -> dict:
    """train/val/id_test from the other datasets' 80/10/10 parts; ood_test = 100% of the held-out set."""
    P = out_paths(cfg)
    policy = cfg.get("cross_dup_policy", "exclude_all")
    if policy not in ("flag_only", "exclude_train", "exclude_all"):
        raise ValueError(f"cross_dup_policy must be flag_only|exclude_train|exclude_all, got {policy!r}")
    lodo = [d for d in cfg["datasets"] if d in manifests]
    extras = [d for d in cfg.get("extra_datasets", []) if d in manifests]
    summary = {}
    for fold in cfg.get("folds", lodo):
        pool = [d for d in lodo if d != fold]
        ex = _dup_exclusions({d: manifests[d] for d in lodo + extras}, dups, fold, pool, policy)
        parts = {"train": [], "val": [], "id_test": []}
        n_excl = {"train": 0, "eval": 0}
        for d in pool:
            m = manifests[d]
            tr = m[m["split"] == "train"]
            va = m[m["split"] == "val"]
            te = m[m["split"] == "test"]
            n_excl["train"] += int(tr["image_id"].isin(ex["train"][d]).sum())
            n_excl["eval"] += int(va["image_id"].isin(ex["eval"][d]).sum() + te["image_id"].isin(ex["eval"][d]).sum())
            parts["train"].append(tr[~tr["image_id"].isin(ex["train"][d] | (ex["eval"][d] if policy == "exclude_all" else set()))])
            parts["val"].append(va[~va["image_id"].isin(ex["eval"][d])])
            parts["id_test"].append(te[~te["image_id"].isin(ex["eval"][d])])
        out = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
        vc = int(cfg.get("val_max_images", 0) or 0)
        n_val_uncapped = len(out["val"])
        if vc and n_val_uncapped > vc:
            rng = np.random.default_rng([int(cfg["split_seed"]), zlib.crc32(f"valcap_{fold}".encode())])
            keep = stratified_subsample(out["val"]["label"].to_numpy(), vc, rng)
            out["val"] = out["val"].iloc[keep].reset_index(drop=True)
        out["ood_test"] = manifests[fold].reset_index(drop=True)
        extra_rows = []
        for d in extras:
            m = manifests[d]
            drop = ex["train"][d] if policy != "flag_only" else set()
            extra_rows.append(m[~m["image_id"].isin(drop)])
        out["extra_train"] = pd.concat(extra_rows, ignore_index=True) if extra_rows else manifests[fold].iloc[0:0]

        fdir = P["folds"] / fold
        fdir.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, d in out.items():
            cols = MANIFEST_COLS + [c for c in ("group_key", "split_group", "official_split") if c in d.columns]
            p = fdir / f"{name}.csv"
            d[cols].to_csv(p, index=False)
            files[name] = {"path": str(p), "n": int(len(d)), "sha256": sha256_file(p),
                           "class_counts": class_counts(d["label"].to_numpy()).tolist() if len(d) else [0] * 5}
        atomic_write_json(fdir / "fold_meta.json", {
            "fold": fold, "pool_datasets": pool, "split_seed": cfg["split_seed"], "cross_dup_policy": policy,
            "excluded_train_rows": n_excl["train"], "excluded_eval_rows": n_excl["eval"],
            "val_uncapped": n_val_uncapped, "val_max_images": vc, "files": files})
        print(f"\n=== fold {fold}: train={len(out['train'])} val={len(out['val'])} (uncapped {n_val_uncapped}) "
              f"id_test={len(out['id_test'])} ood_test={len(out['ood_test'])} extra_train={len(out['extra_train'])} "
              f"| dup-excluded train={n_excl['train']} eval={n_excl['eval']}")
        print(f"    class counts  train {files['train']['class_counts']}  val {files['val']['class_counts']}  "
              f"id_test {files['id_test']['class_counts']}  ood_test {files['ood_test']['class_counts']}")
        print("    per-CORN-threshold ratios on the TRAIN pool:")
        print(corn_threshold_table(out["train"]["label"].to_numpy()).to_string(index=False))
        summary[fold] = {k: v["n"] for k, v in files.items()}
    return summary
