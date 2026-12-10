# ERGOcr

Reads the results table off photos of rowing ergometer (erg) screens and writes it out as CSV.

For each photo, a YOLO model finds the screen, the screen is flattened with a perspective warp, the table grid is located, and PaddleOCR reads every cell. The result is a CSV with the workout, date, and one row per split.

Example output (`results/test1.csv`):

```
# workout,3x2500m7:00r
# date,Jan 20 2026

time,meter,/500m,s/m
26:08.7,7500,1:44.5,30
8:37.5,2500,1:43.5,30
...
```

The full write-up is in `paper/ErgOCR_Paper.pdf`.

## How it works

`run_ocr.py` runs three steps on every image in `images/`:

1. **Find the screen** (`screen_finder`): YOLO11n (`best.pt`) detects the erg screen. The crop is padded, its outline is found from edge contours, and it is warped to a square.
2. **Find the table** (`create_table`): Hough lines locate the header line, then the row and column grid lines are placed relative to it and snapped onto real edges.
3. **Read the cells** (`preform_ocr_table`): each cell is cropped and read with PaddleOCR (`PP-OCRv5_server_rec`). The text is cleaned per column (times reformatted to `M:SS.s`, dates normalised, stroke rate digits only), the expected number of rows is worked out from the workout description (e.g. `3x2500m`, `4000m`, `20:00`), and everything is assembled into a CSV string.

**Finding the screen (step 1).** Left to right: the original photo, the YOLO detection (green box), the padded crop, the edge map, the contour hulls with the four screen corners picked out, and the final perspective-warped screen.

![Screen finding pipeline: original photo, YOLO box, crop, edge map, corner detection, warped screen](docs/screen_finder_fig.png)

**Reading the table (steps 2 and 3).** (1) The table grid is drawn on the warped image, (2) each cell is cropped on its own, and (3) each crop is read with OCR and reformatted into the CSV structure.

![OCR process: structured table, cropped cells, CSV output](docs/ocr_process_fig.png)

If one image fails, its CSV contains an `ERROR: ...` line and the run continues.

**OCR model:** this uses Paddle's released pre-trained recognition model, downloaded automatically on first run. The original fine-tuned weights I seem to have misplaced or accidently deleted, so accuracy may be somewhat lower than in the paper.

## Setup

Currently only configured to run MIT Engaging Cluster

### On the MIT ORCD Engaging cluster

Build the environment (a CPU job, about 8 minutes). It is created in `~/orcd/scratch/envs/ergocr`:

```bash
sbatch env/build_env.sbatch
```

Run the OCR on a GPU node:

```bash
sbatch env/run_ocr.sbatch
```

The job logs are written to `env/logs/`.

To run interactively instead:

```bash
salloc -p mit_normal_gpu -G 1 -c 8 --mem=32G -t 1:00:00
module load miniforge/25.11.0-0
source activate ~/orcd/scratch/envs/ergocr
python run_ocr.py
```

## Usage

```bash
python run_ocr.py [--images images] [--out results] [--device gpu:0]
```

| Option | Default | Meaning |
|---|---|---|
| `--images` | `images/` | Folder of input photos |
| `--out` | `results/` | Folder for output CSVs (`<image name>.csv`) |
| `--device` | `gpu:0` | Paddle device; use `cpu` to run without a GPU |

Each output is named after its image, so re-running overwrites the matching file in `results/`.

