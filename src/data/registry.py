"""Raw-dataset readers: one function per dataset, one place for the label mapping.

Every reader returns ``(records_df, info)``.

``records_df`` columns
    image_id       unique within the dataset (string)
    source         dataset name
    label          ICDR grade 0..4  (-1 only for the hash-only segmentation set)
    patient_id     real patient id when the dataset encodes one, else None
    group_key      key used to keep images of one patient/exam in ONE split.
                   = patient_id when known, otherwise a conservative heuristic
                   (Messidor-2: acquisition date; DDR: filename prefix) or None
    raw_path       path of the raw image (relative to the repo root as configured)
    official_split the dataset's own split name (information only; splits are redone)

``info`` has ``mapping`` (rows of the printed label-mapping table), ``dropped``
(reason -> count), and ``provenance`` (free text about where labels come from).

Nothing here modifies raw data.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

LODO_DATASETS = ("eyepacs", "aptos", "messidor2", "ddr")
EXTRA_DATASETS = ("idrid", "fgadr")          # extra grading sets (training only, opt-in)
HASH_ONLY_DATASETS = ("idrid_seg",)          # only fingerprinted for the duplicate report
ALL_DATASETS = LODO_DATASETS + EXTRA_DATASETS + HASH_ONLY_DATASETS
NUM_CLASSES = 5

_COLS = ["image_id", "source", "label", "patient_id", "group_key", "raw_path", "official_split"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def read_csv_rows(path: str | Path) -> list[list[str]]:
    """Robust CSV reader: handles BOMs and the ``\\r\\r\\n`` endings of the
    EyePACS test labels / IDRiD labels (pandas would mis-split them)."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln for ln in text.replace("\r", "\n").split("\n") if ln.strip()]
    return [[c.strip() for c in ln.split(",")] for ln in lines]


def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except (TypeError, ValueError):
        return False


def _existing(dir_path: str | Path) -> set[str]:
    try:
        return {e.name for e in os.scandir(dir_path)}
    except FileNotFoundError:
        return set()


def _finish(rows: list[dict], source: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_COLS)
    if len(df) == 0:
        raise RuntimeError(f"{source}: no records found - is data/raw populated?")
    if df["image_id"].duplicated().any():
        dup = df.loc[df["image_id"].duplicated(), "image_id"].head(3).tolist()
        raise ValueError(f"{source}: duplicate image_id values, e.g. {dup}")
    df["label"] = df["label"].astype(int)
    lab = set(df["label"].unique())
    if source != "idrid_seg" and not lab.issubset(set(range(NUM_CLASSES))):
        raise ValueError(f"{source}: labels outside 0..4: {sorted(lab)}")
    return df


def _rel(p: Path) -> str:
    return str(p)


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def load_eyepacs(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "eyepacs"
    rows, dropped = [], {}
    for split, csv_name, sub in (("train", "trainLabels.csv", "train"),
                                 ("test", "testLabels.csv.csv", "test")):
        csv = root / csv_name
        have = _existing(root / sub)
        n_missing = 0
        for r in read_csv_rows(csv)[1:]:
            name, level = r[0], r[1]
            if not _is_int(level):
                continue
            fn = f"{name}.jpeg"
            if fn not in have:
                n_missing += 1
                continue
            patient = name.split("_")[0]                    # "10_left" -> "10"
            rows.append(dict(image_id=name, source="eyepacs", label=int(level), patient_id=patient,
                             group_key=f"eyepacs_{patient}", raw_path=_rel(root / sub / fn),
                             official_split=split))
        if n_missing:
            dropped[f"{split}: label row without image file"] = n_missing
    info = dict(
        mapping=[("level 0..4", "0..4", "used as given (No DR, Mild, Moderate, Severe, Proliferative)")],
        dropped=dropped,
        provenance=("Kaggle EyePACS DR-detection labels (trainLabels.csv + testLabels.csv.csv). "
                    "patient_id = numeric prefix of '<id>_left|right' (both eyes of a patient share it). "
                    "Label noise of this dataset is NOT verified here."),
    )
    return _finish(rows, "eyepacs"), info


def load_aptos(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "aptos"
    have = _existing(root / "train_images")
    rows, dropped = [], {}
    n_missing = 0
    for r in read_csv_rows(root / "train.csv")[1:]:
        if len(r) < 2 or not _is_int(r[1]):
            continue
        fn = f"{r[0]}.png"
        if fn not in have:
            n_missing += 1
            continue
        rows.append(dict(image_id=r[0], source="aptos", label=int(r[1]), patient_id=None, group_key=None,
                         raw_path=_rel(root / "train_images" / fn), official_split="train"))
    if n_missing:
        dropped["train: label row without image file"] = n_missing
    n_unl = max(len(read_csv_rows(root / "test.csv")) - 1, 0) if (root / "test.csv").exists() else 0
    dropped["test.csv images: no labels shipped (unused)"] = n_unl
    info = dict(
        mapping=[("diagnosis 0..4", "0..4", "used as given")],
        dropped=dropped,
        provenance=("APTOS 2019 train.csv (diagnosis). test.csv ships no labels so only the 'train' "
                    "images are used. No patient ids exist: within-dataset duplicates are handled by "
                    "perceptual hashing only."),
    )
    return _finish(rows, "aptos"), info


_M2_DATE = re.compile(r"^(\d{8})_")


def load_messidor2(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "messidor2"
    img_dir = root / "messidor-2" / "images"
    have = _existing(img_dir)
    group_mode = opts.get("messidor2_group", "date")        # date | none
    rows, dropped = [], {"adjudicated_gradable=0 (ungradable, no grade provided)": 0}
    n_missing = 0
    for r in read_csv_rows(root / "messidor_data.csv")[1:]:
        name, grade, gradable = r[0], r[1], r[3]
        if gradable != "1" or not _is_int(grade):
            dropped["adjudicated_gradable=0 (ungradable, no grade provided)"] += 1
            continue
        if name not in have:
            n_missing += 1
            continue
        m = _M2_DATE.match(name)
        gk = f"m2_{m.group(1)}" if (group_mode == "date" and m) else None
        rows.append(dict(image_id=Path(name).stem, source="messidor2", label=int(grade), patient_id=None,
                         group_key=gk, raw_path=_rel(img_dir / name), official_split="all"))
    if n_missing:
        dropped["label row without image file"] = n_missing
    info = dict(
        mapping=[("adjudicated_dr_grade 0..4", "0..4", "used as given"),
                 ("adjudicated_gradable = 0", "dropped", "grade column is empty for these images")],
        dropped=dropped,
        provenance=("Labels = Krause et al. 2018 (Ophthalmology) ADJUDICATED 5-point ICDR grades, "
                    "from messidor_data.csv / messidor_readme.txt - NOT the original Messidor reference "
                    "grades. No patient id or eye-pair id is shipped. Group heuristic "
                    f"messidor2_group={group_mode!r}: all images acquired on the same date (filename "
                    "prefix YYYYMMDD) stay in one split; this is a conservative SUPERSET of any "
                    "same-exam eye pair (that the pair shares the date is UNVERIFIED but assumed)."),
    )
    return _finish(rows, "messidor2"), info


_DDR_PAT = re.compile(r"^(\d{3})-(\d+)-(\d+)\.\w+$")


def load_ddr(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "DDR-dataset" / "DR_grading"
    use_fn = bool(opts.get("ddr_group_from_filename", True))
    rows, dropped = [], {}
    for split in ("train", "valid", "test"):
        txt = root / f"{split}.txt"
        if not txt.exists():
            continue
        have = _existing(root / split)
        n_ungr = n_missing = 0
        for ln in txt.read_text(errors="replace").splitlines():
            parts = ln.split()
            if len(parts) != 2 or not _is_int(parts[1]):
                continue
            fn, g = parts[0], int(parts[1])
            if g == 5:                                      # DDR 'ungradable'
                n_ungr += 1
                continue
            if fn not in have:
                n_missing += 1
                continue
            m = _DDR_PAT.match(fn)
            gk = f"ddr_{m.group(1)}-{m.group(2)}" if (use_fn and m) else None
            rows.append(dict(image_id=Path(fn).stem, source="ddr", label=g, patient_id=None, group_key=gk,
                             raw_path=_rel(root / split / fn), official_split=split))
        dropped[f"{split}: grade 5 = ungradable (dropped)"] = n_ungr
        if n_missing:
            dropped[f"{split}: label row without image file"] = n_missing
    info = dict(
        mapping=[("grade 0..4", "0..4", "used as given"),
                 ("grade 5 (ungradable / poor quality)", "dropped", "never enters any pool, split or test")],
        dropped=dropped,
        provenance=("DDR DR_grading/{train,valid,test}.txt. Only filenames shaped NNN-NNNN-NNN.jpg carry a "
                    "patient-like prefix (first two tokens -> group_key); timestamp-named files get no group. "
                    "Whether the prefix really is a patient id is UNVERIFIED."),
    )
    return _finish(rows, "ddr"), info


def load_idrid(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "B. Disease Grading"
    rows = []
    for split, folder, csv in (("train", "a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"),
                               ("test", "b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv")):
        img_dir = root / "1. Original Images" / folder
        have = _existing(img_dir)
        for r in read_csv_rows(root / "2. Groundtruths" / csv)[1:]:
            if len(r) < 2 or not _is_int(r[1]) or f"{r[0]}.jpg" not in have:
                continue
            rows.append(dict(image_id=f"{split}_{r[0]}", source="idrid", label=int(r[1]), patient_id=None,
                             group_key=None, raw_path=_rel(img_dir / f"{r[0]}.jpg"), official_split=split))
    info = dict(mapping=[("Retinopathy grade 0..4", "0..4", "used as given (macular-edema column ignored)")],
                dropped={}, provenance="IDRiD part B (Disease Grading), train+test labels. Extra grading set only.")
    return _finish(rows, "idrid"), info


def load_fgadr(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "FGADR-Seg-set_Release" / "Seg-set"
    have = _existing(root / "Original_Images")
    rows, n_missing = [], 0
    for r in read_csv_rows(root / "DR_Seg_Grading_Label.csv"):
        if len(r) < 2 or not _is_int(r[1]):                 # header row (if any)
            continue
        stem = Path(r[0]).stem
        if f"{stem}.png" not in have:
            n_missing += 1
            continue
        rows.append(dict(image_id=stem, source="fgadr", label=int(r[1]), patient_id=None, group_key=None,
                         raw_path=_rel(root / "Original_Images" / f"{stem}.png"), official_split="seg_set"))
    info = dict(mapping=[("DR_Seg_Grading_Label.csv col 2, 0..4", "0..4", "used as given (file has no header)")],
                dropped={"label row without image file": n_missing} if n_missing else {},
                provenance=("FGADR Seg-set image-level grades (3 ophthalmologists). Licence: non-commercial, "
                            "no redistribution; cite Zhou et al., arXiv:2008.09772."))
    return _finish(rows, "fgadr"), info


def load_idrid_seg(raw_root: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_root) / "A. Segmentation" / "1. Original Images"
    rows = []
    for split, folder in (("train", "a. Training Set"), ("test", "b. Testing Set")):
        d = root / folder
        for fn in sorted(_existing(d)):
            if fn.lower().endswith(".jpg"):
                rows.append(dict(image_id=Path(fn).stem, source="idrid_seg", label=-1, patient_id=None,
                                 group_key=None, raw_path=_rel(d / fn), official_split=split))
    info = dict(mapping=[("(no grade used)", "-1", "fingerprinted for the duplicate report only")],
                dropped={}, provenance="IDRiD part A (segmentation) originals; hash-only.")
    return _finish(rows, "idrid_seg"), info


_LOADERS = {
    "eyepacs": load_eyepacs, "aptos": load_aptos, "messidor2": load_messidor2, "ddr": load_ddr,
    "idrid": load_idrid, "fgadr": load_fgadr, "idrid_seg": load_idrid_seg,
}


def load_records(name: str, raw_root: str = "data/raw", opts: dict | None = None):
    if name not in _LOADERS:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(_LOADERS)}")
    return _LOADERS[name](raw_root, opts or {})


def format_mapping_table(infos: dict[str, dict]) -> str:
    """Human-readable label-mapping table (printed by scripts/00_preprocess.py)."""
    lines = ["LABEL MAPPING (raw -> project 5-class ICDR 0..4)", "-" * 78]
    for ds, info in infos.items():
        lines.append(f"[{ds}]")
        for raw, mapped, note in info["mapping"]:
            lines.append(f"   {raw:<38} -> {mapped:<8} {note}")
        for reason, n in info["dropped"].items():
            lines.append(f"   dropped: {reason:<52} n={n}")
        lines.append(f"   provenance: {info['provenance']}")
    return "\n".join(lines)

