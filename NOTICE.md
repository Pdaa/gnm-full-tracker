# Third-party notices

- **GNM** — © Google LLC, Apache License 2.0. https://github.com/google/gnm
  - GNM Body (`models/body_*`): template mesh, triangles, the 88-joint
    deformation rig's skinning weights (8 per vertex), 20 identity components
    (8 skeletal PCA modes + 12 body modes) as 8-bit values.
  - GNM Head and its `edge_xxs` landmark model, the OpenXR expression mapper
    and `selftest/crop.png` (from the GNM sample data) (`models/head_*`,
    `models/landmarks_edge_xxs.tflite`, `models/openxr_*`), as converted for
    the GNM Face Tracker.
- **MediaPipe Tasks Vision** (`lib/mediapipe/`) and the Pose / Hand Landmarker
  models (`models/*.task`) — © Google LLC, Apache License 2.0.
- **LiteRT.js** (`lib/litert.js`, `lib/wasm/`) — © Google LLC, Apache License 2.0.
- **Manifold** (`lib/manifold/`) — Apache License 2.0. https://github.com/elalish/manifold
