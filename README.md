# GNM Full Tracker

Face **and** body tracking in the browser with Google's
[GNM](https://github.com/google/gnm) models: the
[GNM Body Tracker](https://pdaa.github.io/gnm-body-tracker/) and the
[GNM Face Tracker](https://pdaa.github.io/gnm-face-tracker/) in one app, driving
one GNM Body.

**Open it:** https://pdaa.github.io/gnm-full-tracker/

- **Body:** MediaPipe Pose (33 points in 3D) → the 64 joints of GNM Body, with
  its 88-joint swing-twist rig. **Fingers** adds the MediaPipe Hand Landmarker
  for both hands. **Lock legs** for sitting at a desk.
- **Face:** the GNM Face Tracker's pipeline (GNM's 729-point face landmark
  model with LiteRT.js + GNM Head fitting) runs on a crop around your head,
  found from the body points. GNM Body's face uses exactly the same 383
  expression components as GNM Head (only the vertex order differs), so the
  tracked expression goes straight onto the body's face, and the fitted head
  pose replaces the rough one from the body points. For the first couple of
  seconds look at the camera with a neutral face (or press **Recalibrate face**).
- 3D view with a floor grid and a **Face close-up** button (key H), or the
  mesh on top of you in the video. Drag/scroll/keys as in the other apps.
- **Panel:** *Pose* (33 joint sliders), *Face* (22 named expressions: blinks,
  brows, jaw, smile, pucker, tongue, pupils…, plus Exaggerate face), *Body*
  (8 proportion + 12 build modes, Random) and *Effects* (Exaggerate, Smoothing,
  Mirror left ↔ right, Freeze pose — holds the expression too — and Walk
  around). Pose and Face each work as **Tracked**, **Add** or **Override**.
- **STL ▾:** the body as shown, with its facial expression, as one closed
  solid on a round base.
- **Send to apps** through ONE relay, `relay/gnm_tracker_relay.py`:
  - Face, as in the GNM Face Tracker: **Unreal Live Link Face** (61 ARKit
    channels, 30 fps, `127.0.0.1:11111`, subject `MaxRandomFace`,
    byte-for-byte the Random Face Glitch Max patch format), **ARKit OSC**
    `/feature <Name> <value>` to 8339 (Max/MSP), FaceOSC / GNM OSC to 8338.
  - Body, as in the GNM Body Tracker: **VMC protocol** to 39539 (Unity EVMC4U,
    Unreal VMC4UE, Blender, Warudo…) and **Body OSC** to 8340.
  - JSON over UDP for either or both (off by default, port 9002).
  In Unreal you can drive a character's face with Live Link Face and its
  body with VMC at the same time.

```
python3 relay/gnm_tracker_relay.py            # all face + body outputs on their default ports
python3 relay/gnm_tracker_relay.py --help
```

The relay listens on `ws://localhost:9982`, so it can run next to the face
(9980) and body (9981) relays. The **Outputs ▾** menu sets every output; the
relay applies changes live and the page remembers them.

Everything runs locally; no video is uploaded. The first visit downloads about
100 MB (body ~30 MB first, the face models ~70 MB in the background); your
browser caches it.

## Files

- `index.html`, `app.js` — the app (from the GNM Body Tracker), `kin.js`, `retarget.js`
- `face.js` — the GNM Face Tracker's landmark model, tracker and fitter as a module
- `models/body_headmap.bin` — for each GNM Body vertex, the GNM Head vertex
  with the same expression data (-1 for none; 9,871 vertices, matched exactly)
- `relay/gnm_tracker_relay.py` — face + body relay

GNM, MediaPipe, LiteRT.js and the models are © Google, Apache 2.0. See NOTICE.md.
