# TanitXR recognizer implementation report

Implemented on July 23, 2026.

## Delivered

- A 21-record TanitXR archive manifest with clean metadata
- All 21 Sketchfab identifiers, public preview images, downloadable flags, and
  CC Attribution-NonCommercial-ShareAlike license metadata
- CPU-only image and 3D multiview preprocessing
- Offline baseline and optional DINOv2 image encoders
- A safe NPZ multiview index
- Strict similarity, margin, view-agreement, and minimum-view rejection gates
- A Streamlit upload interface
- A CLI that emits no stdout on abstention
- Tests, an unknown 3D example, packaging metadata, and full setup documentation

## Verified

- 40 automated tests pass
- The seeded index contains 21 records and 21 reference views
- A three-view exact reference query resolves to the correct Punic Stela record
- A one-view query abstains with exit code 3 and zero stdout characters
- A synthetic non-archive OBJ renders successfully and abstains with zero
  stdout characters
- The local Streamlit UI shows all 21 archive records, returns grounded details
  for a verified match, and renders no archive details on abstention

## Important production step

The committed baseline is an operational smoke-test index, not a production
vision model. Add the licensed TanitXR 3D assets under `data/models`, build a
DINOv2 index, collect real held-out photographs plus hard negative objects, and
calibrate the gate before public deployment.

See the repository's `README.md` for commands and data layout.

