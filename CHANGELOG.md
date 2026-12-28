# Changelog

## 0.2.1 — Unreleased

Pipeline version `0.2.1`. Basketball detectors keep player/ball classes only and merge stacked partial-body player boxes. `scripts/build_library.py` processes a clip manifest into `library.json` and honors `HOOP_DATA_ROOT` for library, processed, and catalog paths.

## 0.2.0 — Unreleased

Pipeline version `0.2.0`. Crop, RTMW3D-X pose, dip/set/release phases, Base/Upper motion features, NBA library matching, Streamlit Jumpshot Creator, visual QA, Docker CPU/GPU images, and Playwright UI checks are in place.

`shot.json` stores phases, Base features, Upper features, and match ids/distances. Schema version stays `1`.

## 0.1.0 — Unreleased

Initial repository scaffold: Python package layout, `uv` workflow, and version smoke test.
