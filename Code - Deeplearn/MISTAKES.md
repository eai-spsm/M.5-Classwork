# Traps in the dataset and mistakes in the old preset

The data is handwritten **Thai digits** (๐ to ๙), 28x28 pixels, dark ink on a white background.

| File | What it is |
|---|---|
| `dataset.csv` | The original assigned file, unchanged |
| `dataset2.csv` | The file we use: cleaned copy of `dataset.csv` (656 rows) |
| `dataset - Copy.csv` | In-between copy with only part of the cleanup, not used |
| `final.py` | The old preset, with its mistakes |
| `final2.py` | Fixed version, fixes marked `# FIXED n:`, reads `dataset2.csv` |

## 1. Traps in `dataset.csv`

Line numbers count the header as line 1.

### Layout

| Trap | What goes wrong |
|---|---|
| First column is a row number with an empty header | Read as a 785th pixel. Rows numbered above 255 then fail the pixel range check |
| Label column is `Label`, not `label` | Code written for `train.csv` raises `KeyError` |
| 720 rows is close to 784 pixels | Easy to use the row count as the input size |
| Blank row (line 331) | A row with no data |
| 20 repeated rows | The same image can be in both training and validation |
| Black ink on white | Opposite of MNIST (white on black). Matters if the data is mixed |

### Bad pixel values

| Value | Lines |
|---|---|
| empty cell | 86, 121, 188, 254, 260, 276, 341, 430, 473, 519, 526, 552, 576, 615, 650 |
| `abc` | 5, 520, 626 |
| `?` | 301, 361, 574 |
| `--` | 486, 602, 604 |
| `null` | 265, 303 |
| `N/A` | 497 |
| `-50` | 120, 203, 293, 599 |
| `300` | 426, 435 |
| `999` | 500 |
| `1024` | 147, 310, 458 |

### Bad labels

| Label | Lines | Note |
|---|---|---|
| `11` | 51, 399, 722 | Not a digit |
| `10` | 92, 242 | Not a digit |
| `99` | 491 | Not a digit |
| empty | 382, 630 | Missing |
| `three` | 311 | The image is a 3. Cleaning drops it |
| `' 7 '` | 532, 637 | **Wrong label: both images are a Thai 2 (๒)** |

The `' 7 '` rows are the hardest trap. The spaces disappear when the value is converted to a
number, so the rows pass every check and train the model with the wrong answer.
In `dataset2.csv` they are corrected to `2` (row numbers 505 and 676).

### How `dataset2.csv` was cleaned

| Step | Rows |
|---|---|
| `dataset.csv` | 721 |
| Remove the blank row | 720 |
| Remove rows with a bad pixel or label (`three` is kept as `3`) | 675 |
| Remove repeated rows | 656 |

The two `' 7 '` labels are changed to `2`. Pixel values are not edited, and row numbers in the first
column are the same as in `dataset.csv`, so a row can be traced back.

## 2. Mistakes in the old preset (`final.py`)

| # | Mistake | Result | Fix in `final2.py` |
|---|---|---|---|
| 1 | CSV path starts at the folder above the repository | File not found when run from another folder | Path built from the script's folder |
| 2 | `db2 = np.sum(dZ2) / m` | One number for 10 neurons, always about 0, so `b2` never learns. No error shown | `np.sum(dZ2, axis=1, keepdims=True) / m` |
| 3 | `db1 = np.sum(dZ1) / m` | All hidden biases move together. No error shown | `np.sum(dZ1, axis=1, keepdims=True) / m` |
| 4 | Repeated rows are kept | Validation accuracy can look better than it is | `drop_duplicates()` |
| 5 | Plot always draws 90 images | `IndexError`: the validation set has fewer | Draw at most as many as there are |
| 6 | `read_csv` without `index_col=0` | Row number read as a pixel, hundreds of good rows dropped | `index_col=0` |
| 7 | `W1` shape `(10, 720)` | Shape error: 720 is the row count | `(10, 784)` |
| 8 | Titles and colors also assume 90 images | `IndexError` | Same limit as mistake 5 |

Mistakes 2 and 3 are also still in `main_train.py`.

The accuracy table in the comments at the top of the preset was not measured on this data.
