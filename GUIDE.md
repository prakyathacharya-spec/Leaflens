# LeafLens: full guide

The short version is in [README.md](README.md). This guide covers the results,
training, testing and settings.

## 📊 Final results (13 species, 24 Dec 2026)

Both models were trained on the same cleaned split (2,119 unique photos) and
tested on the same **325 held-out photos**. Photos of the same scene are never
in both training and testing.

| | Keras EfficientNetB0 | YOLOv8n-cls | **Both, averaged (used by the app)** |
|---|---|---|---|
| Test accuracy (325 photos) | 98.8% | 99.1% | **99.4%** |
| Test macro-F1 | 0.992 | 0.969 | 0.978 |
| Wrong name shown to the user | 1 | 3 | **0** |
| Right, but shown as "not sure" | 1 | 0 | 3 |
| Model file size | 44.9 MB | 3.0 MB | both files |

On all 4,113 dataset photos (most were used in training, so this is not a fair
accuracy score) the app names 4,106 correctly, says "not sure" for 7 and never
shows a wrong name. One photo takes about 0.1 to 0.15 s on an Intel Mac CPU.

**Why average two models?** They make different mistakes. When one is wrong, the
other pulls the score down, so the app says "not sure" instead of naming the
wrong plant. This was better on the validation photos too, not only on the test
photos. On a slow computer, set `api.backend: yolo` in `configs/config.yaml` to
use only the small model. The detailed results are in `reports/metrics_both.json`,
`metrics_keras.json` and `metrics_yolo.json`.

**Honest caveats for the report:**
- An earlier version of this project reported 100%. That was too high, because
  photos of the same flower, taken moments apart, were in both training and
  testing. The scores above fix this.
- All photos come from the same few collections (similar places and cameras).
  Accuracy on photos from elsewhere will probably be lower.
- Gold Croton (3 test photos), Indian Borage (4), Song of India (5) and Insulin
  Plant (9) have too few test photos for a reliable score of their own.
- Echeveria and Gold Croton come from only one or two real places, so their test
  photos still look a lot like their training photos.
- Every Gold Croton photo shows a hand holding the plant, and the heatmap shows
  that the models partly look at the hand. Photos without hands would help most.
- The app only knows these 13 species. A photo of a different plant can still be
  confidently misnamed.

---

## 1. Setup (one time)

You need **Python 3.11** (3.9 to 3.12 also work; **3.13 does not**, because
TensorFlow does not support it yet). Check your version with `python3 --version`.

**macOS / Linux**

```bash
cd path/to/this/folder
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
cd path\to\this\folder
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

The install is large (TensorFlow + PyTorch, about 2 GB) and takes a few minutes.
Every time you open a new terminal, run `source .venv/bin/activate` (or
`.venv\Scripts\Activate.ps1` on Windows) before the commands below.

## 2. Try it now in demo mode

*(This copy already includes a trained model, so the app starts in live mode.
Use `--demo`, described below, to see demo mode.)*

You don't need a dataset or a trained model to see the app:

```bash
python -m src.api.main
```

Open **http://127.0.0.1:8000** in your browser.

A yellow **Demo mode** banner means no trained model was found. Results are
**sample results only**. In demo mode the app looks at how much leaf-green or
flower colour a photo has, so a plant photo gives a confident sample answer and
a photo of a wall gives "Hmm, I'm not sure". This lets you test every screen.
You can force demo mode at any time with `python -m src.api.main --demo`.

Pages: **Scan** · **My Scans** (last 10, saved in your browser) ·
**Plant Library** · **Model Insights** · **About**.

**Smooth on any laptop.** The ⚡ button in the top bar sets the visual quality:
**Auto** (default), **Smooth** or **Rich**. In Auto, LeafLens starts in Rich
and switches itself to Smooth if the laptop starts dropping frames. It judges
this against the screen's own refresh rate, so 30/48/60 Hz screens are not
mistaken for slow ones. It also switches when Chrome reports the CPU is
running hot, when the battery is low, or on very weak hardware. Background
effects pause after 25 s without input or when the window is in the
background, so the laptop doesn't keep heating up. Smooth mode keeps the same
look but stops all background motion. You can also open
`http://127.0.0.1:8000/?perf=lite` to force it.

Keyboard shortcuts on the Scan page: **U** upload · **C** webcam ·
**⌘/Ctrl + V** paste a photo · **⌘/Ctrl + K** search the library ·
**Esc** start over or close a panel. The ☀/☾ button switches between the dark
"lab" look and the light ivory look.

## 3. Add your dataset

Put your images in **one folder per species** inside `data/raw/`:

```
data/raw/
├── rose/
│   ├── IMG_0001.jpg
│   └── ...
├── hibiscus/
├── money_plant/
└── ...
```

- The folder name becomes the species label, so use lowercase words joined by `_`,
  for example `money_plant`. The app shows it as "Money Plant".
- `.jpg`, `.jpeg`, `.png` and `.webp` files are all accepted. iPhone `.heic` photos
  are converted when you import them from a zip, and the app can open them directly.
- Any number of species works. New folders are picked up automatically.
- Aim for at least 50 photos per species, and similar numbers per species.

**Got a .zip?** Import it in one step (works with `species/` or
`train/species/` + `test/species/` layouts, skips photos you already have, and
converts iPhone HEIC photos to JPG):

```bash
python -m src.data.import_zip ~/Desktop/archive.zip
```

> **About the current dataset (13 species, 4,113 photos from three zips).**
> Many photos are copies: after removing them, 2,119 unique photos remain.
> Many of those are still nearly alike, because they are bursts or video frames
> of one flower. `prepare_data` therefore finds photos of the **same scene** and
> keeps each scene on one side of the split. Without this, the model would be
> tested on flowers it had already seen a moment earlier, and the score would
> look better than it is. Report the numbers from `python -m src.evaluate`, not
> from the zip's own train/test folders.
>
> **Few scenes:** Echeveria comes from only two real scenes, and Gold Croton
> from one visit to one place. Their test photos still look a lot like their
> training photos, so photos of *other* plants of these species are a harder test.
>
> **Small species:** Gold Croton (19 unique photos), Indian Borage (27), Song of
> India (35) and Insulin Plant (62) have very few test photos, so their scores
> are less certain. More photos of these would help most.

## 4. Prepare → train → evaluate → run

Run these in order, from the project folder, with the venv active:

```bash
python -m src.data.prepare_data
```
This checks every image, skips broken files, removes exact and near-duplicate
photos, groups photos of the same scene (so no photo or scene is in both train and
test), makes a split close to 70 / 15 / 15 in `data/processed/`, and saves `class_names.json` and
`dataset_report.json`. It also adds an empty entry for each new species to
`data/plant_info.json`. The first run takes a few minutes, because it compares the
photos with each other; later runs reuse the result.

```bash
python -m src.train --model keras
```
This trains Model A and saves `models/keras_best.keras`. The first run downloads
ImageNet weights (about 16 MB) and caches resized images, so later runs start
faster.

```bash
python -m src.evaluate --model keras
```
This tests the model on photos it never saw and saves `reports/metrics.json`,
`confusion_matrix.png` and `per_class_recall.png`.

```bash
python -m src.api.main
```
The demo banner is gone, and the app now uses your trained model.
(Train both models after changing the dataset: see Model B below.)

**To train and compare Model B (YOLOv8):**

```bash
python -m src.train --model yolo
```

```bash
python -m src.evaluate --model yolo
```

When both are trained, the app averages them. Test that combination with
`python -m src.evaluate --model both`. To use only one, set `api.backend` in
`configs/config.yaml` to `keras` or `yolo`.

**Optional extras**

```bash
python -m src.export --model keras --format tflite
```
```bash
python -m pytest
```

Every training run (run id, model, settings, macro-F1 and weights path) is
logged to `experiments.db`, a SQLite file. You can open it with
[DB Browser for SQLite](https://sqlitebrowser.org/) or in Python:

```python
from pathlib import Path
from src.models.registry import list_runs
for run in list_runs(Path("experiments.db")):
    print(run["run_id"], run["model"], run["val_macro_f1"])
```

## 5. Plant details shown with each result

| Section | What it tells you |
|---|---|
| **Why this plant?** | A button under the photo. It colours the parts the model looked at most (red = mattered most) |
| **Watering, sunlight, notes** | Basic care |
| **Is it safe at home?** | A badge for pets and one for children: Safe, Take care, Toxic or Not confirmed |
| **Grow it right** | Soil mix in percentages, fertilizer, common pests and what to do |
| **Oxygen level** | Lower, Medium or Higher compared with the other plants |

Everything except the heatmap comes from `data/plant_info.json`. So does each plant's
own colour (`color`), used for its card, its result and its petal on the Scan page. The 13 dataset
species were **checked on 2026-12-24** against sources that were opened and read,
mainly university extension services, the RHS, the ASPCA and the Pet Poison
Helpline. Every section has a **Sources** button. Please read these limits:

- **Soil mixes** are general mixes for that type of plant unless the app says
  otherwise. We only found specific mixes for aloe and roses.
- **Oxygen levels** are typical estimates, never measured from the photo. Only
  hibiscus and geranium are based on published measurements. One potted plant
  adds very little oxygen to a room.
- **"Not confirmed" does not mean safe.** It means we found no reliable source.
  If a pet or child eats a plant, call a vet or a doctor.

To change an entry, edit the text, update its `sources`, and keep
`"verified": true` only if you checked the new information. Changes show up
after a page refresh, with no restart needed. The entries for rose, marigold,
jasmine and similar are only used in demo mode.

> Care tips are general guidance for home gardeners. Local climate matters, so
> check with a local nursery or agricultural extension office for your region.

## 6. Settings

Everything lives in `configs/config.yaml`. The settings you are most likely to
change are:

| Setting | Default | Meaning |
|---|---|---|
| `api.backend` | both | `both` (average of the two models), `yolo` (fastest) or `keras` |
| `api.confidence_threshold` | 0.6 | Below this the app says "not sure" (a score exactly 0.6 is kept) |
| `keras.backbone` | efficientnetb0 | or `mobilenetv3small` (faster) / `mobilenetv3large` |
| `keras.epochs_frozen` / `epochs_finetune` | 6 / 24 | Training length for the two stages (stops early when it stops improving) |
| `yolo.weights` | yolov8n-cls.pt | `yolov8s-cls.pt` is bigger and more accurate but slower |
| `data.near_duplicate_max_distance` | 4 | How similar two photos must be to count as duplicates |

> **Why 0.6?** With *n* species the top score is never below 1/*n*, so a low
> threshold (like 0.25) would reject almost nothing. With the final models, every
> wrong answer on the 325 test photos scores below 0.5, and 95% of correct answers
> score above 0.9. Our non-plant test images (noise, text, sky, shapes, bricks)
> stay below 0.55. Blank or very dark photos are also caught by
> `api.min_image_detail`.

To try a quick training run, add `--epochs 2`.

## 7. Tests

```bash
python -m pytest
```

| Test | Requirement | File |
|---|---|---|
| T1 | A clear plant photo returns a species and a score | `tests/test_api.py` |
| T2 | A score exactly at the threshold is kept | `tests/test_api.py` |
| T3 | A corrupt or non-image file gives a clear error | `tests/test_api.py` |
| T4 | A photo with no plant returns "not sure" | `tests/test_api.py` |
| T5 | The API returns the top 3 in order | `tests/test_api.py` |
| T6 | A duplicate in train and test is caught by prepare_data | `tests/test_data.py` |
| T7 | Evaluation outputs all metrics | `tests/test_evaluate.py` |
| T8 | One prediction takes 1 second or less on CPU | `tests/test_speed.py` |
| – | Photos of one scene never cross the split | `tests/test_scenes.py` |
| – | Heatmap, iPhone photos and complete plant details | `tests/test_features.py` |

T8 uses your trained model if one exists. Otherwise it times an untrained model
with the same architecture. On the Intel Mac this project was built on, Keras
takes about 110 ms per photo and YOLO about 45 ms.

## 8. Project structure

```
configs/config.yaml       all settings
data/raw/                 your dataset (one folder per species)
data/processed/           train/ val/ test/ + class_names.json + reports
data/plant_info.json      care tips shown in the app
models/                   best weights + class_names.json used by the app
reports/                  evaluation JSON + charts
experiments.db            log of every training run
src/config.py             reads the config
src/data/                 import_zip, prepare_data, scenes, preprocess (shared by training & app), augment, plant_info
src/models/               keras_model, yolo_model, predictor, registry (SQLite)
src/train.py              python -m src.train --model keras|yolo
src/evaluate.py           python -m src.evaluate
src/export.py             ONNX / TFLite export
src/api/                  FastAPI app (main.py) + response shapes
static/                   web app (HTML, CSS, JavaScript)
tests/                    pytest tests T1–T8, plus scene grouping and the plant details
notebooks/                dataset exploration notebook
```

**How labels stay correct:** `prepare_data` writes the label order to
`data/processed/class_names.json`. Training copies it to
`models/class_names.json`, and the app reads the labels from there, never from
an assumed order. If you add species, run prepare and train again.

**Same preprocessing everywhere:** `src/data/preprocess.py` converts to RGB,
resizes and normalises. Training, evaluation and the app all use it, and a test
checks that the training and prediction paths give identical numbers.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for tensorflow==2.16.2` | Your Python is 3.13 or newer. Install Python 3.11 and recreate the venv. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project folder (the one with `README.md`) and use `python -m ...`. |
| Banner says "Demo mode" after training | Check `models/` contains `keras_best.keras` (or `yolo_best.pt`) **and** `class_names.json`. Visit `/health` to see the reason. |
| "Model has N outputs but class_names.json has M species" | You changed the dataset after training. Run prepare_data and train again. |
| `Can't reach the LeafLens server` in the browser | The server isn't running. Start it with `python -m src.api.main`. |
| Webcam button does nothing | Allow camera access in the browser and use `http://127.0.0.1:8000` (webcams only work on localhost or https). |
| Browser says "can't connect" | LeafLens is not running, or still loading. Double-click the start file and wait until the browser opens by itself. |
| Port 8000 already in use | Nothing to do: LeafLens picks the next free port and opens the right address. |
| Training is slow | Use `keras.backbone: mobilenetv3small`, fewer epochs, or a GPU. YOLO is faster on CPU. |
| Out of memory while caching | Lower `keras.batch_size`, or delete `data/cache/` and use fewer or smaller photos. |
| Charts missing on the Insights page | The page loads Chart.js from the internet. When offline it falls back to simple bars and a table. |
| Imbalance warning from prepare_data | Some species have far more photos. Class weights help, but adding photos to small classes helps most. |
| YOLO ONNX/TFLite export installs packages | Ultralytics installs `onnx` and similar packages the first time you export. This is normal. |
| Intel Mac | Already handled: TensorFlow 2.16.2 and PyTorch 2.2.2 are the last versions for Intel Macs, and requirements.txt pins them. |
