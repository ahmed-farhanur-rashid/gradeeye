# Raw Dataset Inventory (`data/raw/`)

**Verified on:** `2026-11-04`
**Configured `raw_root` in `configs/data.yaml`:** `data/raw` (matches on-disk layout directly; no config change required).
**Multiprocessing PIL verification (`Image.open(p).verify()` across 12 workers):** **109,069 / 109,069 images opened and verified OK (`0` corrupted/unreadable files, completed in `7.0s`).**

---

## 1. Per-Dataset File Count, Disk Size, and PIL Verification Summary

| Dataset Key | Role | Directory Path | Total Files on Disk | Size (GiB / `du -sh`) | Gradable/Active Images | PIL Verified OK | PIL Failed |
|---|---|---|---:|---|---:|---:|---:|
| `eyepacs` | LODO fold | `data/raw/eyepacs` | 88,704 | `89.138 GiB` (`90G`) | 88,702 | 88,702 | 0 |
| `aptos` | LODO fold | `data/raw/aptos` | 5,592 | `9.515 GiB` (`9.6G`) | 3,662 | 3,662 | 0 |
| `messidor2` | LODO fold | `data/raw/messidor2` | 1,751 | `2.298 GiB` (`2.4G`) | 1,744 | 1,744 | 0 |
| `ddr` | LODO fold | `data/raw/DDR-dataset/DR_grading` | 13,676 | `13.211 GiB` (`15G` total DDR) | 12,522 | 12,522 | 0 |
| `idrid` | Extra grading | `data/raw/B. Disease Grading` | 520 | `0.198 GiB` (`204M`) | 516 | 516 | 0 |
| `fgadr` | Seg + extra grading | `data/raw/FGADR-Seg-set_Release/Seg-set` | 9,420 | `4.168 GiB` (`4.2G`) | 1,842 | 1,842 | 0 |
| `idrid_seg` | Seg + pHash only | `data/raw/A. Segmentation` | 527 | `0.548 GiB` (`563M`) | 81 | 81 | 0 |
| **TOTAL** | | | **120,190** | **`119.076 GiB`** | **109,069** | **109,069** | **0** |

*(Note: `data/raw/` also contains unused folders `C. Localization` (`204M`) and `drive` (`29M`), which are untouched.)*

---

## 2. Label Files, Columns, Row Counts, and Excluded Rows

| Dataset Key | Label File Path | Header / Columns | Total Lines | Data Rows | Kept Rows | Dropped / Excluded Rows |
|---|---|---|---:|---:|---:|---|
| `eyepacs` | `data/raw/eyepacs/trainLabels.csv` | `['image', 'level']` | 35,127 | 35,126 | 35,126 | `0` |
| `eyepacs` | `data/raw/eyepacs/testLabels.csv.csv` | `['image', 'level', 'Usage']` (`\r\r\n` endings) | 53,577 | 53,576 | 53,576 | `0` |
| `aptos` | `data/raw/aptos/train.csv` | `['id_code', 'diagnosis']` | 3,663 | 3,662 | 3,662 | `0` |
| `aptos` | `data/raw/aptos/test.csv` | `['id_code']` (no labels shipped) | 1,929 | 1,928 | 0 | `1,928` (unlabelled Kaggle test images, unused) |
| `messidor2` | `data/raw/messidor2/messidor_data.csv` | `['image_id', 'adjudicated_dr_grade', 'adjudicated_dme', 'adjudicated_gradable']` | 1,749 | 1,748 | 1,744 | `4` (`adjudicated_gradable=0`, empty grade) |
| `ddr` | `data/raw/DDR-dataset/DR_grading/train.txt` | Whitespace-separated `<filename> <grade>` (no header) | 6,835 | 6,835 | 6,260 | `575` (`grade 5` = ungradable) |
| `ddr` | `data/raw/DDR-dataset/DR_grading/valid.txt` | Whitespace-separated `<filename> <grade>` (no header) | 2,733 | 2,733 | 2,503 | `230` (`grade 5` = ungradable) |
| `ddr` | `data/raw/DDR-dataset/DR_grading/test.txt` | Whitespace-separated `<filename> <grade>` (no header) | 4,105 | 4,105 | 3,759 | `346` (`grade 5` = ungradable) |
| `idrid` | `data/raw/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv` | `['Image name', 'Retinopathy grade', 'Risk of macular edema', ...]` | 414 | 413 | 413 | `0` (image_id prefixed `train_IDRiD_NNN` to avoid collision with test `IDRiD_001..103`) |
| `idrid` | `data/raw/B. Disease Grading/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv` | `['Image name', 'Retinopathy grade', 'Risk of macular edema']` | 104 | 103 | 103 | `0` (image_id prefixed `test_IDRiD_NNN`) |
| `fgadr` | `data/raw/FGADR-Seg-set_Release/Seg-set/DR_Seg_Grading_Label.csv` | No header: `<filename>, <grade>` (e.g. `['0000_1.png', '2']`) | 1,842 | 1,842 | 1,842 | `0` |
| `idrid_seg` | `data/raw/A. Segmentation/1. Original Images/{a. Training Set, b. Testing Set}` | Directory scan (`54` train + `27` test `.jpg` originals) | — | 81 | 81 | `0` (`label = -1`, hash-only) |

---

## 3. Class Counts per Dataset (ICDR Grades `0..4`)

| Dataset Key | Total Kept | Grade `0` (No DR) | Grade `1` (Mild) | Grade `2` (Moderate) | Grade `3` (Severe) | Grade `4` (Proliferative) |
|---|---:|---:|---:|---:|---:|---:|
| `eyepacs` | **88,702** | 65,343 (73.67%) | 6,205 (7.00%) | 13,153 (14.83%) | 2,087 (2.35%) | 1,914 (2.16%) |
| `aptos` | **3,662** | 1,805 (49.29%) | 370 (10.10%) | 999 (27.28%) | 193 (5.27%) | 295 (8.06%) |
| `messidor2` | **1,744** | 1,017 (58.31%) | 270 (15.48%) | 347 (19.90%) | 75 (4.30%) | 35 (2.01%) |
| `ddr` | **12,522** | 6,266 (50.04%) | 630 (5.03%) | 4,477 (35.75%) | 236 (1.88%) | 913 (7.29%) |
| `idrid` | **516** | 168 (32.56%) | 25 (4.84%) | 168 (32.56%) | 93 (18.02%) | 62 (12.02%) |
| `fgadr` | **1,842** | 101 (5.48%) | 212 (11.51%) | 595 (32.30%) | 647 (35.12%) | 287 (15.58%) |
| `idrid_seg` | **81** | — (`label = -1`, hash-only) | — | — | — | — |
| **4 LODO Total** | **106,630** | **74,431** | **7,475** | **18,976** | **2,591** | **3,157** |

