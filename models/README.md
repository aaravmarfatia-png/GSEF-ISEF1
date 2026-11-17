# models/

Drop your trained YOLOv8 model(s) here as `.tflite` files: one model that
detects both species, or one Spirulina model plus one Chlorella model. Any file
name works, and so do subfolders (for example a whole Ultralytics export
folder). A running scanner loads them within about 5 seconds.

- **Which model is which** comes from the class names stored in each file, so
  keep the classes named "Spirulina" (or "Arthrospira") and "Chlorella". For a
  file without names, put "spirulina" or "chlorella" in the file or folder
  name.
- **A Roboflow dataset is not a model.** If you put a dataset folder here
  (images, labels and `data.yaml`), the scanner will say so. Train it first on
  Google Colab or Linux with `python tools/train_model.py "<folder>/data.yaml"`,
  then copy the `.tflite` file it makes into this folder. Datasets here are
  kept out of git and the submission zip.
- **Have a `.pt` file?** Convert it with `python tools/export_model.py best.pt --data data.yaml`.
- **Several exports of one model** (for example `_float32` and `_int8`): the
  8-bit one is used.

Check the models on the Pi before trusting their counts:

```bash
python -m bioscan.check_model --image photo_of_a_slide.jpg
```

It shows which file is used for each species, the input size and speed, and
saves `data/model_check.jpg` with the detections drawn on it (green =
Arthrospira, red = Chlorella).
