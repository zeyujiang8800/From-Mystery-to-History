# TanitXR Object Recognizer

A local, closed-world visual recognizer for objects in the
[TanitXR archive](https://tanitxr.org/archive/). It accepts one 3D model or
several photographs, retrieves the closest archived object, applies four
independent rejection gates, and exposes archive metadata only when every gate
passes.

This is deliberately not a classifier that must always pick a label. Unknown or
ambiguous objects produce no archive details.

## What is implemented

- Bounded TanitXR archive metadata synchronization
- A seeded manifest of the archive's 21 current object records
- Image and CPU-only 3D multiview preprocessing
- Headless `.glb`, `.gltf`, `.obj`, `.ply`, and `.stl` point-cloud rendering
- An offline deterministic encoder for smoke tests and a lazy DINOv2 encoder
- An NPZ multiview index with no pickle payloads
- Similarity, top-two margin, view-agreement, and minimum-view gates
- Direct, grounded metadata lookup after a verified match
- Streamlit upload interface and a machine-readable CLI
- Offline unit tests for ingestion, rendering, retrieval, and abstention

## Architecture

```text
3D model or multi-view photographs
  -> deterministic visual views
  -> image encoder
  -> nearest archive candidates
  -> strict open-set rejection gate
       -> abstain: no archive details
       -> accept: exact manifest record
```

The language/details stage is a keyed record lookup. An LLM is not involved in
the identity decision and is not needed to run the project. A constrained
summary model can be added later, but it should receive only the accepted
record.

## Quick start

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe .\scripts\sync_archive.py `
  --output .\data\archive.json `
  --thumbnails-dir .\data\reference_images `
  --best-effort
.\.venv\Scripts\python.exe .\scripts\build_index.py `
  .\data\archive.json .\data\index.npz `
  --models-dir .\data\models `
  --references-dir .\data\reference_images `
  --encoder baseline `
  --skip-missing
.\.venv\Scripts\streamlit.exe run app.py
```

The baseline is intentionally lightweight. It lets the full pipeline run
offline, but it is not the production-quality recognizer.

## Add the licensed 3D archive assets

The sync command records each embedded Sketchfab UID but never downloads 3D
files. Review every model's license, then place authorized assets under
`data/models` using the UID from `data/archive.json`:

```text
data/models/
  ee0fd037ee6745c1b6218d93d34e81c4.glb
  d08fc4a67e0d473783f23af5c2a46fe8.glb
  ...
```

Rebuild the index after adding assets. The builder prefers a same-ID local model
and produces 12 deterministic views by default.

## Build a DINOv2 index

Install the optional ML dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"
```

Then explicitly allow the first model download:

```powershell
.\.venv\Scripts\python.exe .\scripts\build_index.py `
  .\data\archive.json .\data\index.npz `
  --models-dir .\data\models `
  --references-dir .\data\reference_images `
  --encoder dinov2 `
  --model-name facebook/dinov2-small `
  --allow-model-download `
  --skip-missing
```

After that first build, the app loads weights only from the local model cache.
It never initiates a model download.

## CLI contract

Supply one 3D file:

```powershell
.\.venv\Scripts\python.exe .\scripts\recognize.py .\query.glb
```

Or three or more photographs:

```powershell
.\.venv\Scripts\python.exe .\scripts\recognize.py `
  .\front.jpg .\side.jpg .\back.jpg
```

- Verified match: JSON record on standard output, exit code `0`
- Abstention: no standard output, exit code `3`
- `--diagnostics`: gate details on standard error

The Streamlit interface follows the same contract: it renders no archive record
when the gate abstains.

## Rejection gate

Defaults are intentionally conservative:

| Gate | Default |
| --- | ---: |
| Mean visual similarity | `>= 0.86` |
| Top-1 minus top-2 margin | `>= 0.04` |
| Query views voting for top candidate | `>= 60%` |
| Number of query views | `>= 3` |

These are engineering defaults, not calibrated production thresholds. Before a
public deployment:

1. Capture held-out real photographs of every archived object.
2. Assemble hard negatives: visually similar statues, stelae, capitals, and
   fragments that are not the archived instances.
3. Choose thresholds on that held-out set for the required false-accept rate.
4. Keep an untouched test set and report false accepts, false rejects, and
   per-object recall.

Synthetic views of one scan improve viewpoint coverage, but they are not
independent examples of the object class.

## Repository layout

```text
app.py                         Streamlit interface
data/archive.json              Synchronized metadata manifest
data/models/                   Authorized local 3D assets (ignored)
data/reference_images/         Downloaded thumbnails/renders (ignored)
scripts/sync_archive.py        Metadata and optional thumbnail sync
scripts/build_index.py         Multiview embedding index builder
scripts/recognize.py           Strict recognition CLI
src/tanitxr_recognizer/
  archive.py                   Ingestion and manifest schema
  geometry.py                  Image/3D preprocessing
  embeddings.py                Baseline and DINOv2 encoders
  retrieval.py                 Index, scoring, and rejection gates
  service.py                   Grounded application orchestration
tests/                         Offline test suite
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

No test downloads models or depends on a live website.

## Rights and deployment

TanitXR's Sketchfab models may carry per-item Creative Commons licenses,
including noncommercial and share-alike terms. Verify and record each asset's
license before downloading, training, redistribution, or commercial use.
Downloaded models and reference images are intentionally excluded from version
control.

