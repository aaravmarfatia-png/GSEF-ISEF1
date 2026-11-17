# models/

Put the trained 8-bit quantized detector here as **`model.tflite`**.

`python -m bioscan` loads `models/model.tflite` by default
(override with `--model PATH`).

After copying it in, check that its input/output tensors match what the
decoder expects before trusting any counts:

```bash
python -m bioscan.detector models/model.tflite
```
