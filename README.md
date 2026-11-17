# BioScan

Detects *Chlorella vulgaris* contamination in *Arthrospira platensis*
(Spirulina) cultures on a hemocytometer slide. A Raspberry Pi 4 reads a USB
webcam on the microscope, runs an 8-bit TFLite model, shows the result on a
local screen, and sends an email when contamination reaches 2 %. A Raspberry
Pi Pico moves the slide through a 5 × 5 grid and back to the start. Everything
except the email works offline.

```text
contamination = Chlorella / (Arthrospira + Chlorella)
```

A slide with no cells reads 0 % with the status "no cells".

Each pass visits the 25 grid stops, counts cells at each one, returns the stage
to (0, 0), and then checks the total against the 2 % limit. Results are
appended to `results/scan_log.csv`.

## Layout

| Path | What it does |
| --- | --- |
| `bioscan/config.py` | All settings |
| `bioscan/camera.py` | USB webcam capture (OpenCV), or a video file instead |
| `bioscan/detector.py` | Model inference and output decoding |
| `bioscan/counting.py` | Counts, contamination, status |
| `bioscan/status.py` | The only status words the display may show |
| `bioscan/stage.py` | Serial link to the Pico, grid path |
| `bioscan/alerts.py` | Threshold check, email, dry run |
| `bioscan/scanner.py` | Scan loop and CSV log |
| `bioscan/display.py` | Page shown on the Pi's screen |
| `bioscan/simulate.py` | Simulated Pico and synthetic sample video |
| `bioscan/screen_test.py`, `bioscan/motor_test.py` | Practice runs |
| `pico/main.py` | Pico stage firmware |
| `analysis/analyze.py` | Model vs manual count analysis |
| `models/` | Put `model.tflite` here |
| `samples/sample_field.mp4` | Synthetic test video (not real cells) |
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

## Setup

### Raspberry Pi 4 (Raspberry Pi OS 64-bit, Bookworm or later)

```bash
sudo apt update && sudo apt install -y python3-venv v4l-utils
cd bioscan
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo usermod -aG dialout,video $USER   # then log out and back in
v4l2-ctl --list-devices                # /dev/videoN -> camera index N
```

Copy the model to `models/model.tflite` and check its tensor shapes:

```bash
python -m bioscan.detector models/model.tflite
```

### Pico (MicroPython)

1. Hold BOOTSEL, plug in the Pico, and copy the MicroPython `.uf2` for the
   Pico from micropython.org onto the `RPI-RP2` drive.
2. Copy the firmware: `pip install mpremote && mpremote cp pico/main.py :main.py`
   (or open it in Thonny and save it to the Pico as `main.py`).
3. Move the stage by hand to the top-left grid cell **before** powering on. That
   spot becomes (0, 0), and the firmware won't move outside 0–2000 steps on
   either axis.

### Email

Set these environment variables. For Gmail, use an app password.

```bash
export BIOSCAN_SMTP_HOST=smtp.gmail.com
export BIOSCAN_SMTP_PORT=587
export BIOSCAN_SMTP_USER=you@gmail.com
export BIOSCAN_SMTP_PASSWORD='app password'
export BIOSCAN_EMAIL_TO=you@gmail.com,partner@example.com
```

If they aren't set, alerts still show on screen and in the CSV log.

### Laptop (tests, practice runs, analysis)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Running a scan

```bash
python -m bioscan                     # model, webcam 0 and Pico; runs until Ctrl-C
python -m bioscan --camera-index 1    # another webcam (or BIOSCAN_CAMERA_INDEX=1)
python -m bioscan --passes 3          # stop after 3 passes
python -m bioscan --dry-run           # log alerts to results/dry_run_alerts.log, don't email
python -m bioscan --no-stage          # no Pico; all 25 frames taken in place
```

The display is at `http://127.0.0.1:5050`. To show it full screen on the Pi:
`chromium-browser --kiosk http://127.0.0.1:5050`.

With no hardware at all (stub detections, sample video, simulated Pico):

```bash
python -m bioscan --video samples/sample_field.mp4 --simulate-stage --stub --dry-run
```

## Practice runs

**Screen test.** This plays a video through the real display code while scans
run, and measures how often the screen updates. It then runs passes at 1.00 %,
1.96 %, 1.98 %, 2.00 % (three ways), 3.00 % and an empty slide, and checks that
an alert fires on exactly the passes at or above 2 %. Alerts go to the dry-run
log unless you add `--send-email`.

```bash
python -m bioscan.screen_test                                   # sample video, stub detections
python -m bioscan.screen_test --model models/model.tflite --video my_clip.mp4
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
- `GRID_PITCH_STEPS` in `config.py` (400) needs calibrating so one move equals
  one grid square.
- The decoder works out the model's output layout from its tensor shape. Check
  this against your exported model.
