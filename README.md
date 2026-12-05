# BioScan

Detects *Chlorella vulgaris* contamination in *Arthrospira platensis*
(Spirulina) cultures on a hemocytometer slide. A Raspberry Pi 4 reads a USB
webcam on the microscope, runs an 8-bit TFLite model, shows the result on a
screen, and sends an email when contamination reaches 2 %. A Raspberry Pi Pico
moves the slide through a 5 × 5 grid and back to the start.

Once installed it runs on its own: it starts when the Pi is switched on, needs
no keyboard or laptop, and keeps working without internet (emails wait until
the connection is back).

```text
contamination = Chlorella / (Arthrospira + Chlorella)
```

A slide with no cells reads 0 % with the status "no cells".

## Visuals

Poster-ready charts and diagrams (300 dpi PNG for printing, plus vector PDF)
are in `visuals/`. The charts use only real project data.

**Results.** Our measured results against the design goals: processing speed
on the Raspberry Pi 4, margin of error at 2 % and at 15 %+ Chlorella, and mean
average precision. The values are in `visuals/reported_results.csv`; edit that
file and run `python visuals/make_results_chart.py` if they change.

![Results compared with our design goals](visuals/results_summary.png)

**Manual vs. automated counts.** Each trained model counted every photo in its
held-out test set (33 Spirulina, 62 Chlorella), and the count is compared with
the labelled (manual) count. Spirulina: r² = 0.83, 222 found vs. 211 labelled,
test mAP50 74.0 %. Chlorella: r² = 0.97, 698 vs. 625, test mAP50 83.1 %. Both
models are YOLOv8n, started from pretrained weights and fine-tuned for 100
epochs in Google Colab. The data is in `models/bioscan_runs/results/`. Copy it
to `results/` and run `python visuals/make_model_charts.py` to redraw the chart.

![Manual vs. automated counts](visuals/manual_vs_model.png)

**Training data.** Both species: 960 distinct photos (332 Spirulina, 628
Chlorella vulgaris), split 770 / 95 / 95 (80 / 10 / 10 %) for training,
validation and testing, with 2,262 labelled Spirulina filaments and 5,991
labelled Chlorella cells. Each photo is counted once and is in only one split
(see "Leak-free training sets" below).

![Training data](visuals/training_data.png)

**Spirulina training data.** Statistics of all 2,262 labelled filaments
in the 332 distinct Spirulina photos. Filaments point in every direction and are
a median of 12 times longer than they are wide, so an upright box around a
typical filament is about 77 % background. That is why the Spirulina model uses
rotated boxes.

![Spirulina training data](visuals/spirulina_dataset.png)

**Software validation.** The alert-threshold test (an alert on exactly the
passes at or above 2 %, 8 of 8 correct) and the live-display smoothness test.
Both ran on the real scanner code with a simulated stage and the synthetic
sample video; repeat them on the Pi once the models are trained.

![Software validation](visuals/system_validation.png)

Regenerate the charts with:

```bash
python tools/dedup_split.py "path/to/Spirulina Detection" training/spirulina
python tools/prepare_chlorella.py "path/to/Chlorella vulgaris Detection" training/chlorella
python visuals/make_charts.py training/spirulina training/chlorella
```

Results charts (model vs. manual counts, accuracy, regression, Bland-Altman)
come from `python -m analysis.analyze your_counts.csv` once real counts are
recorded. Don't put the charts made from `analysis/sample_counts.csv` on a
poster: that data is synthetic.

### Diagrams

How the system fits together, and how a scan becomes an alert
(`python visuals/make_visuals.py`):

![BioScan system architecture](visuals/system_architecture.png)

![From slide to alert](visuals/scan_to_alert.png)

## Layout

| Path | What it does |
| --- | --- |
| `bioscan.toml` | Settings, with their defaults |
| `bioscan/service.py` | Runs unattended: self-check, retries, schedule, shutdown |
| `bioscan/settings.py` | Reads the settings file |
| `bioscan/camera.py` | USB webcam capture (OpenCV), or a video file instead |
| `bioscan/detector.py` | Model inference, output decoding, class names from the model file |
| `bioscan/check_model.py` | Checks a model before you trust it |
| `bioscan/counting.py` | Counts, contamination, status |
| `bioscan/status.py` | The only status words the display may show |
| `bioscan/stage.py` | Serial link to the Pico, grid path, saved stage position |
| `bioscan/alerts.py` | Threshold check, email, alert queue, dry run |
| `bioscan/scanner.py` | One scan pass and the results CSV |
| `bioscan/display.py` | Page shown on the Pi's screen |
| `bioscan/simulate.py` | Simulated Pico and synthetic sample video |
| `bioscan/screen_test.py`, `bioscan/motor_test.py` | Practice runs |
| `pico/main.py` | Pico stage firmware |
| `deploy/` | systemd service, install/uninstall, Pico flashing, full-screen display |
| `tools/train_model.py`, `tools/export_model.py` | Train a dataset / convert `best.pt` to `.tflite` (run on Colab or Linux) |
| `analysis/analyze.py` | Model vs manual count analysis |
| `models/` | Drop the YOLOv8 `.tflite` model(s) here (any name, subfolders OK) |
| `samples/sample_field.mp4` | Synthetic test video (not real cells) |
| `visuals/` | Poster charts and diagrams, and the scripts that draw them |
| `tests/` | Tests; hardware mocks are in `tests/fakes.py` |

## Hardware

| Part | Qty |
| --- | --- |
| Raspberry Pi 4 (2 GB is enough) + 32 GB microSD | 1 |
| Official Pi 4 USB-C power supply (5.1 V, 3 A) | 1 |
| USB (UVC) webcam, mounted on the microscope eyepiece | 1 |
| Microscope with about 400× magnification | 1 |
| Raspberry Pi Pico (plain, not W) | 1 |
| 28BYJ-48 stepper motor with ULN2003 driver board | 2 |
| 5 V, 2 A supply for the motor boards | 1 |
| USB data cable, Pi to Pico | 1 |
| Small HDMI display | 1 |
| Hemocytometer, jumper wires | |

Wiring (Pico GPIO to ULN2003 IN1–IN4): X axis GP2–GP5, Y axis GP6–GP9. Connect
the motor supply's ground to a Pico GND pin. Don't power the motors from the Pico.

## Install on the Pi

Use Raspberry Pi OS (64-bit, with desktop), Bookworm or later. Copy the project
to the Pi, for example to `~/bioscan`, then:

```bash
cd ~/bioscan
cp /path/to/best_int8.tflite models/
sudo deploy/install.sh
```

The installer:

- creates `.venv` and installs `requirements.txt`
- copies `bioscan.toml` to `/etc/bioscan/bioscan.toml` (it keeps an existing one)
- installs and starts the `bioscan` systemd service, which starts at boot and
  restarts 5 s after any crash
- sets the desktop to log in automatically, turns off screen blanking, and
  opens the display full screen at login (skip this with `--no-kiosk`). This
  uses the labwc desktop that current Raspberry Pi OS images use; on an older
  Wayfire desktop, add `kiosk = /home/pi/bioscan/deploy/kiosk.sh` under
  `[autostart]` in `~/.config/wayfire.ini` instead

Then flash the Pico (once):

1. Hold BOOTSEL, plug the Pico into the Pi, and copy the MicroPython `.uf2` for
   the Pico from micropython.org onto the `RPI-RP2` drive.
2. Run `deploy/flash_pico.sh`. It saves the firmware on the Pico as `main.py`,
   so it runs at every power-up, and checks that the Pico answers.

Before each power-on, put the stage on the top-left grid cell: that is where
the Pico starts counting from.

Useful commands:

```bash
systemctl status bioscan              # is it running?
sudo systemctl restart bioscan        # after changing settings
sudo systemctl stop bioscan           # sends the stage home and turns the coils off
journalctl -u bioscan -b              # warnings and errors since boot
tail -f ~/bioscan/data/logs/bioscan.log
```

### Uninstall

```bash
sudo deploy/uninstall.sh              # removes the service and the full-screen display
sudo deploy/uninstall.sh --purge      # also deletes /etc/bioscan and the data folder
```

## Adding the models

The scanner can use either one model that detects both species, or two
single-species models: one for Spirulina (Arthrospira) and one for Chlorella.
Copy the `.tflite` file(s) into `models/` (subfolders are fine, so you can
drop in a whole export folder). A running scanner loads them within about 5
seconds, and replacing a file later works the same way.

- Each model's class names, stored in the file by Ultralytics, tell the
  scanner which species it detects. Keep the classes named "Spirulina" (or
  "Arthrospira") and "Chlorella".
- With two models, both run on every frame and their cells are added
  together. If either model fails on a frame, the frame is skipped, because
  counting only one species would make the contamination look wrong. If both
  models claim the same cell, the more confident one is kept
  (`model.cross_model_iou`).
- Rotated-box (OBB) models, which suit long Spirulina filaments, and ordinary
  box models both work. 8-bit and float both work, and the input size is read
  from the file.
- Frames are letterboxed (scaled and padded with gray) the same way
  Ultralytics does it, so cells keep the shape they had in training.

The display says what's wrong if something is off: a training dataset instead
of a model, only one of the two species, a `.pt` file, or classes that aren't
either species.

### Training a model from a Roboflow dataset

A Roboflow export (images, labels and `data.yaml`) is training data, not a
model. Train it on Google Colab with a GPU (or on Linux). Ultralytics can't
export TFLite on the Pi, or on a Mac with Python 3.13 or newer.

First build leak-free training sets on your computer (see below), then train
them:

```bash
pip install ultralytics
python tools/train_model.py training/spirulina/data.yaml    # rotated boxes, picked from the labels
python tools/train_model.py training/chlorella/data.yaml    # ordinary boxes
```

### Leak-free training sets

A test score only means something if the test photos are new to the model.
Two problems in the Roboflow exports would make test scores too high:

- **Repeated photos.** The Spirulina export has 532 images but only 332
  distinct photos (200 were uploaded twice), and Roboflow's random split put
  copies of 18 of the 33 test photos into the training set.
- **Masks and resized copies.** The "Vulgaris" export holds each Chlorella
  photo twice (full size and a 640×640 copy), with the copies split
  independently, plus 596 black-and-white segmentation masks labelled as if
  they were photos. Don't train on it.

Build the training sets with:

```bash
python tools/dedup_split.py "path/to/Spirulina Detection" training/spirulina
python tools/prepare_chlorella.py "path/to/Chlorella vulgaris Detection" training/chlorella
```

`dedup_split.py` keeps one copy of each photo (grouped by the original file
name Roboflow keeps in front of `_jpg.rf.<hash>`) and splits the photos
80/10/10 with a fixed seed. Both scripts hard-link the photos, so no disk space
is used, never change the source folder, and write a `data.yaml` without a
`path:` line, so the `training/...` folders can be zipped and trained anywhere.

The Chlorella photos come as `distinct/` and `clusters/` groups with box
labels in `bbs/`, so `tools/prepare_chlorella.py` turns them into a training set
first. It uses the full-size originals (the 640×640 copies are squashed from
4:3 to square), counts both label classes as Chlorella vulgaris, splits each
group 80/10/10 with a fixed seed, and hard-links the photos so no disk space is
used. The source folder isn't changed.

Each run prints the `.tflite` file to copy into `models/`. If you already have
trained weights (`best.pt`), use `python tools/export_model.py best.pt --data data.yaml`
instead.

Train on images like the ones the scanner will see: the same microscope,
webcam and magnification. If the Chlorella model only ever saw Chlorella, it
may mistake bits of Spirulina for Chlorella, so include images that have
Spirulina in them (with only the Chlorella labelled) in its training set.

Then check the models on the Pi with a photo of a real slide:

```bash
python -m bioscan.check_model --image slide.jpg     # saves data/model_check.jpg with the boxes drawn
```

## Settings

All settings are in one file, `/etc/bioscan/bioscan.toml` on the Pi (the
project's `bioscan.toml` lists every setting with its default). The main ones:

| Setting | Default |
| --- | --- |
| `camera.index` | `0` (or a path such as `/dev/v4l/by-id/...`, which survives replugging) |
| `alerts.threshold_percent` | `2.0` |
| `email.smtp_host`, `username`, `password`, `to` | blank (email off until filled in) |
| `scan.interval_minutes` | `5` |
| `stage.serial_port` | `"auto"` |
| `system.retry_seconds` | `5` |

For Gmail use `smtp.gmail.com`, port 587 and an app password. The file is only
readable by root and the scanner's user. Email settings can also come from the
`BIOSCAN_SMTP_*` / `BIOSCAN_EMAIL_*` environment variables.

A mistake in the file doesn't stop the scanner: that value falls back to its
default and a warning appears in the start-up check on the display.

## What it does on its own

- **Start-up check.** On every start it checks the settings, model, webcam,
  Pico, free disk space, data folder and email, and lists the results on the
  display.
- **Missing or unplugged hardware.** If the webcam, Pico or model isn't
  there, a red banner on the display says so and it retries every
  `retry_seconds`. Scanning starts by itself once everything is back. After the
  Pico reconnects, the stage returns to the start.
- **Power cuts.** The stage position is saved to the SD card after every
  move. If the Pico restarts while the stage is stopped, the Pi tells it where
  it is. If power was lost *during* a move, the position is unknown: the
  display asks you to put the slide back at the start and press **Slide is at
  start**, and the stage doesn't move until you do.
- **Alerts without internet.** "Critical" stays on the display whatever
  happens to email, and also after a restart. Emails that can't be sent are
  saved in `data/alerts/outbox.json` and retried every minute, oldest first.
  The display shows how many are waiting.
- **Shutdown.** On `systemctl stop` or a normal shutdown it finishes the
  current move, sends the stage home, turns the motor coils off and closes its
  files. Pulling the power is handled by the power-cut recovery above.

Files on the SD card (under `data/` in the project folder):

| Path | Contents | Size limit |
| --- | --- | --- |
| `logs/bioscan.log` | log | 5 MB × 5 rotated files |
| `results/scan_log_YYYY-MM.csv` | one row per pass | one file per month, 24 months kept |
| `alerts/outbox.json` | unsent alert emails | 200 alerts |
| `last_result.json`, `stage_position.json` | state kept across restarts | tiny |

## Running by hand

On a laptop, or on the Pi with the service stopped:

```bash
python -m bioscan                     # same as the service: reads bioscan.toml
python -m bioscan --video samples/sample_field.mp4 --simulate-stage --stub --dry-run   # no hardware
python -m bioscan --config my.toml --passes 3
```

The options (`--camera-index`, `--video`, `--stub`, `--no-stage`,
`--simulate-stage`, `--dry-run`, `--passes`, `--repeat-delay`, ...) override the
settings file. The display is at `http://127.0.0.1:5050`.

For the tests, practice runs and analysis on a laptop:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Practice runs

**Screen test.** This plays a video through the real display code while scans
run, and measures how often the screen updates. It then runs passes at 1.00 %,
1.96 %, 1.98 %, 2.00 % (three ways), 3.00 % and an empty slide, and checks that
an alert fires on exactly the passes at or above 2 %. Alerts go to the dry-run
log unless you add `--send-email`.

```bash
python -m bioscan.screen_test                                   # sample video, stub detections
python -m bioscan.screen_test --model models/best_int8.tflite --video my_clip.mp4
```

**Motor test.** Put an empty slide on the stage. The test checks that every
grid stop is inside the Pico's limits *before* anything moves, visits all 25
stops, returns to the start and reports the position error. The per-stop
positions are saved to `results/motor_test.csv`.

```bash
python -m bioscan.motor_test              # real Pico
python -m bioscan.motor_test --simulate   # no hardware
```

The motor test can only see the Pico's step count. Check by eye that the slide
ends where it started.

## Data analysis

```bash
python -m analysis.analyze analysis/sample_counts.csv --out analysis_output
```

`analysis/sample_counts.csv` holds synthetic data for trying the script out.
Your own CSV needs one row per slide with these columns:

| Column | Meaning |
| --- | --- |
| `trial`, `concentration_pct`, `run` | slide id, prepared Chlorella %, repeat number |
| `model_target`, `model_contaminant` | model counts (Arthrospira, Chlorella) |
| `manual1_*`, `manual2_*` | the same two counts from each person, counted independently |
| `tp`, `fp`, `fn`, `tn` | Chlorella labelled correctly, Arthrospira labelled as Chlorella, Chlorella missed, Arthrospira labelled correctly |
| `consensus_time`, `alert_time` | seconds; blank if there was no alert |
| `alert_triggered` | 1/0; blank to work it out from the model count |

It reports, and saves to `summary.csv`:

- contamination for the model and each person, and the difference (target ±0.1 percentage points)
- accuracy per concentration (target > 90 %), precision, recall and F1
- alert latency and the false alarm rate below 2 %
- a regression of model vs manual counts with r²
- a paired t-test and a Wilcoxon test (alpha 0.05)
- an equivalence test (TOST) and Bland-Altman limits of agreement

The charts go in the output folder as PNGs.

A p-value above 0.05 only means no difference was detected; it doesn't prove
the model matches a person. Use the equivalence test and the Bland-Altman
limits to judge agreement.

## Tests

No hardware is needed. The webcam, Pico, model and email server are mocked,
and the Pico simulator runs the real firmware code from `pico/main.py`.

```bash
python -m pytest
```

## Limitations

- The stage returns to (0, 0) in step counts, but the 28BYJ-48 gearbox has some
  backlash and there are no limit switches, so the physical position can be
  slightly off.
- `scan.grid_pitch_steps` (400) needs calibrating so one move equals one grid
  square.
- The model code was tested with simulated model files built the way
  Ultralytics builds them, not with a real exported model. Run
  `python -m bioscan.check_model --image slide.jpg` on the Pi with your model
  and check the boxes by eye before trusting the counts.
- Sending the byte Ctrl-C (0x03) to the Pico stops its firmware until it is
  power-cycled. The Pi never sends it, but don't type Ctrl-C into a serial
  terminal connected to the Pico unless you mean to.
# GSEF-ISEF
