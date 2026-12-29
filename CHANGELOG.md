# Changelog

Every version links to its commit: the files exactly as they were, and what changed.

## v1.9.0 — 2026-12-29 · [cbd2f92](https://github.com/Pdaa/gnm-full-tracker/commit/cbd2f92928068d444b688d7b2c17fed296a6c94f)
Face fitting closer to Google's GNM fitter: tongue landmarks out of the main solve, two pose+expression rounds per frame, lighter expression and head-shape regularisation

## v1.8.0 — 2026-12-28 · [3d7b8d2](https://github.com/Pdaa/gnm-full-tracker/commit/3d7b8d2cedb4d36826738530f287839e2c1054bf)
Face fitting follows Google's GNM fitter more closely: neck and eyeball landmarks left out, exact perspective gradient, head shape refined from keyframes spread over time

## v1.7.0 — 2026-12-28 · [7c73ee3](https://github.com/Pdaa/gnm-full-tracker/commit/7c73ee3828f1e69a89ff0ea0564cd60967bebadb)
Smoothing off by default (no lag behind fast movements); a 'Smoothing on' switch in Effects, ?smooth=1 or OSC /full/effects/smoothing_on turns it on

## v1.6.0 — 2026-12-28 · [7b8e809](https://github.com/Pdaa/gnm-full-tracker/commit/7b8e80987763a6a1b7cc072a16b9d4d666a266e7)
Tongue: also detected when it points at the camera, using how unsure Google's landmark model is about the tongue tip; settings over OSC

## v1.5.0 — 2026-12-28 · [9b3348b](https://github.com/Pdaa/gnm-full-tracker/commit/9b3348b606de049eedefd8449a2c4078dca705d0)
Tongue: Google's three tongue collision shapes (tip, middle, back), tongue let out when its tip passes the lower lip, 10x less tongue stiffness; tongue gate settings over OSC

## v1.4.0 — 2026-12-28 · [2c16add](https://github.com/Pdaa/gnm-full-tracker/commit/2c16add167955e2910982cdbcafd0d9f0210247c)
OSC in: every parameter can be set over OSC through the relay (port 9992), with a downloadable OSC map (.json) in the Outputs menu; inner lip rim coloured as lip

## v1.3.0 — 2026-12-28 · [f7b86d3](https://github.com/Pdaa/gnm-full-tracker/commit/f7b86d3dbd9f10172451026c4a10995a76a26fe3)
Sticky lips only when the landmarks say the lips are shut; lips and teeth landmarks count 3x more for the lips and jaw

## v1.2.0 — 2026-12-28 · [00d5247](https://github.com/Pdaa/gnm-full-tracker/commit/00d52473556b30511193b8c70921456f85ef608f)
Sticky lips from GNM's own fitter: lips that almost touch are pulled shut (switch in the Face tab)

## v1.1.0 — 2026-12-28 · [1b964b6](https://github.com/Pdaa/gnm-full-tracker/commit/1b964b641460e0a63009264b8758cb90338b0982)
version badge, update notice and changelog; switch for the mouth collision test in the Face tab

## v1.0.9 — 2026-12-28 · [e8cd7dc](https://github.com/Pdaa/gnm-full-tracker/commit/e8cd7dc142174ef7ba3b218769152a3afc5b4b9c)
mouth collisions (tongue and teeth stay behind the lips)

## v1.0.8 — 2026-12-28 · [4ca1639](https://github.com/Pdaa/gnm-full-tracker/commit/4ca1639981a0f61867c61b6556cfb00d21086757)
tongue gated on reaching past the lower lip

## v1.0.7 — 2026-12-28 · [3c136f8](https://github.com/Pdaa/gnm-full-tracker/commit/3c136f81b9185af775fb3d8d421905ba8baff953)
new name for the tongue/lip landmark file

## v1.0.6 — 2026-12-28 · [27474c1](https://github.com/Pdaa/gnm-full-tracker/commit/27474c1cc673b98e7bcfd10a7ccac592080eb8c3)
tongue gated by mouth opening

## v1.0.5 — 2026-12-28 · [8f2ae3e](https://github.com/Pdaa/gnm-full-tracker/commit/8f2ae3ea41236bd99c89c3a531bd819602b875dc)
blend part colours across triangles (no sawtooth teeth)

## v1.0.4 — 2026-12-27 · [6d7447d](https://github.com/Pdaa/gnm-full-tracker/commit/6d7447d8a41fb973410303e0fed73e14345f4a23)
steadier tongue fit

## v1.0.3 — 2026-12-27 · [4141960](https://github.com/Pdaa/gnm-full-tracker/commit/4141960cefb9dd74d771623bf62d0b69ea3ff253)
track the tongue (from the face tracker)

## v1.0.2 — 2026-12-27 · [47cca09](https://github.com/Pdaa/gnm-full-tracker/commit/47cca0978d3d642f1b8d5650707a0611ad851483)
draw teeth, gums and tongue; lower teeth and tongue follow the tracked expression

## v1.0.1 — 2026-12-27 · [97575a1](https://github.com/Pdaa/gnm-full-tracker/commit/97575a1d9da77c893e2c80dafbd22037b108b3bd)
Face close-up button works with a real mouse click

## v1.0.0 — 2026-12-27 · [d13e4d7](https://github.com/Pdaa/gnm-full-tracker/commit/d13e4d7b4c116c92a01ead043b3844d992d2b318)
face + body tracking on one GNM Body, one relay
