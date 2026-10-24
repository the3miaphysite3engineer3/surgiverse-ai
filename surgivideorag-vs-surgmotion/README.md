# surgivideorag-vs-surgmotion

The product-side project: SurgVideoRAG vs SurgMotion comparison, pilot runs,
and the deployed Firebase webapp.

```
surgivideorag-vs-surgmotion/
  run_pilot.py             pilot runner (retrieval + VQA over clip banks)
  requirements_pilot.txt   pilot dependencies
  surgrag_pilot/           pilot pipeline package
  results*/                pilot outputs per corpus (ent, kaggle, multi, real)
  demo/                    demo assets
  docs/                    design docs
  paper/                   paper drafts/materials
  notebooks/               analysis notebooks
  kaggle_push/             kernels for the Kaggle-side experiments
  surgVideoRAG-firebase/   the deployed webapp -> README.md in there
  webgpu/                  SurgMotion checkpoint + repo (git-ignored, ~4.8 GB)
```

`webgpu/ckpt/SurgMotion-vitl.pt` is the surgical video encoder used by both
the webapp (WebGPU port) and the benchmark harness. The harness imports the
model via `webgpu/SurgMotion_repo/evals/foundation_phase_probing/modelcustom/
vit_encoder_multiclip.py::init_module` - that repo is a third-party clone and
is git-ignored; restore it there if the import path is needed.

Deployed webapp: https://surgvideorag-web.vercel.app (Vercel hosting,
Firebase backend, R2-hosted model weights for the browser side).
