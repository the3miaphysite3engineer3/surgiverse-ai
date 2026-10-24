# kaggle_push/

Kaggle kernel definitions for `kaggle kernels push`. Each subfolder pairs a
`kernel-metadata.json` (slug, dataset/kernel sources, enable_gpu flag) with its
`notebook.ipynb`. Current kernels live under the `georgtawadrous` account, e.g.
`georgtawadrous/surgvideorag-caption-rewrite-supabase` (GPU disabled - the
rewrite runs against the SovereignEG API, not locally).

Push from inside a subfolder:

```powershell
cd kaggle_push/<kernel-dir>
kaggle kernels push -p .
```
