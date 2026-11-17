# models/

Drop your trained YOLOv8 model here as a `.tflite` file. Any name works, for
example `best_int8.tflite` straight from Ultralytics. If the scanner is
running, it loads the file within about 5 seconds; no restart is needed.

- **The classes are matched by name.** The model needs one class named
  Arthrospira (or Spirulina) and one named Chlorella, in either order.
  Ultralytics stores the names inside the file. Other classes, such as debris,
  are ignored.
- **Have a `.pt` file?** The Pi can't run it. Convert it on Google Colab or
  Linux with `python tools/export_model.py best.pt --data data.yaml`, then put
  the `.tflite` file here.
- **More than one `.tflite` here?** The scanner uses the 8-bit one (`*_int8.tflite`).
  Otherwise keep just one, or set `model.path` in the settings.

Check the model on the Pi before trusting its counts:

```bash
python -m bioscan.check_model --image photo_of_a_slide.jpg
```

That prints the classes, input size and speed, and saves
`data/model_check.jpg` with the detections drawn on it (green = Arthrospira,
red = Chlorella), so you can check them by eye. Problems also show on the
scanner's display.
