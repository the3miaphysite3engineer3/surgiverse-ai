# models/

ONNX probe heads from the frozen-feature classification experiments
(notebooks `notebook_probe_ent.ipynb`, `notebook_probe_frozen.ipynb`):

- `probe_phase.onnx` / `probe_phase_single.onnx` (+ `.onnx.data`) - surgical
  phase classification on frozen SurgMotion features
- `probe_ent_surgery.onnx` - ENT surgery probe
- `probe_labels.json`, `probe_ent_labels.json` - class label maps
- `probe_ent_report.json` - evaluation report

Small (4 MB total), kept in git. Training code lives in the notebooks.
