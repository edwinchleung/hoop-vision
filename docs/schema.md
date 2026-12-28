# Shot schema

One processed shot is one versioned record, loaded by `shot_id`. Folder walking is not the API.

## Layout

```
data/processed/{shot_id}/{run_id}/
  meta.json
  pose.npz
  shot.json
  track.json   (optional phone or broadcast shooter lock)
  crop.json    (optional padded shooter crop)
```

Catalog database: `data/catalog/shots.sqlite` (inject a different path in tests).

Reprocessing the same `shot_id` writes a new `run_id` directory. Previous runs stay on disk.

## `meta.json`

| Field | Type |
|-------|------|
| `schema_version` | int |
| `pipeline_version` | str |
| `git_sha` | str |
| `git_dirty` | bool |
| `run_id` | str |
| `shot_id` | str |
| `source_type` | `"broadcast"` \| `"phone"` |
| `player_name` | str \| null |
| `fps` | float |
| `frame_count` | int |
| `camera_notes` | str |
| `model_ids` | `{detector, pose}` strings |
| `model_hashes` | `{detector, pose}` strings |
| `quality_flags` | list[str] |
| `labels` | optional keys: `player_id`, `shot_type`, `make_miss`, `camera_view` |
| `created_at` | str |

Loaders refuse `schema_version` greater than the package `SCHEMA_VERSION`.

## `pose.npz`

| Array | dtype | shape |
|-------|-------|-------|
| `keypoints_3d` | float32 | `[T, J, 3]` |
| `keypoints_2d` | float32 | `[T, J, 2]` |
| `scores` | float32 | `[T, J]` |
| `timestamps` | float32 | `[T]` |
| `keypoints_3d_smooth` | float32 | `[T, J, 3]` (optional) |
| `keypoints_2d_smooth` | float32 | `[T, J, 2]` (optional) |

`J` defaults to 17. Store fps in `meta.json` and per-frame seconds in `timestamps`; do not assume 30 FPS.

`keypoints_2d` are full-frame pixel coordinates. Pose runs on the shooter crop; crop-local joints are shifted by the crop origin before save. If RTMW3D-X emits 133 whole-body joints, only the 17 COCO body joints below are stored.

### COCO-17 joint order

| Index | Joint |
|------:|-------|
| 0 | nose |
| 1 | left_eye |
| 2 | right_eye |
| 3 | left_ear |
| 4 | right_ear |
| 5 | left_shoulder |
| 6 | right_shoulder |
| 7 | left_elbow |
| 8 | right_elbow |
| 9 | left_wrist |
| 10 | right_wrist |
| 11 | left_hip |
| 12 | right_hip |
| 13 | left_knee |
| 14 | right_knee |
| 15 | left_ankle |
| 16 | right_ankle |

## `shot.json`

Filled after pose analysis. Empty objects remain valid on records that have not been analyzed yet.

| Field | Contents |
|-------|----------|
| `phases` | `dip`, `set`, and `release` frame indexes |
| `base_features` | `knee_flexion_curve`, `hip_drop`, `stance_width`, `feet_vs_shoulders`, `feet_minus_shoulders` |
| `upper_features` | `elbow_flare`, `set_point_height`, `release_angle`, `wrist_path_timing` |
| `match` | `base_player_id`, `upper_player_id`, `base_distance`, `upper_distance` when a library match exists |

## `track.json` (optional)

Phone or broadcast shooter lock sidecar. Missing `track.json` is valid for existing records; loaders do not require it. `SCHEMA_VERSION` is unchanged.

| Field | Type |
|-------|------|
| `shot_id` | str |
| `run_id` | str |
| `source_type` | `"phone"` \| `"broadcast"` |
| `boxes` | list of `[x1, y1, x2, y2]` per frame |
| `track_ids` | list of ints per frame (`1` is the locked shooter) |
| `jersey_number` | optional int cue used for lock |
| `identity_uncertain` | optional list of bools, one per frame |
| `team_color` | optional str cue (`home` / `away` or hex) |
| `model_hashes` | optional `{reid, jersey}` content hashes for identity weights used during lock |
| `jersey_reads` | optional per-frame list of jersey numbers or `null` |
| `team_labels` | optional per-frame list of team cluster ids or `null` |

## `crop.json` (optional)

Padded and stabilized shooter crop sidecar. Missing `crop.json` is valid for existing records; loaders do not require it. `SCHEMA_VERSION` is unchanged.

| Field | Type |
|-------|------|
| `shot_id` | str |
| `run_id` | str |
| `frame_width` | int |
| `frame_height` | int |
| `shooter_boxes` | list of original locked `[x1, y1, x2, y2]` per frame |
| `crop_boxes` | list of padded/stabilized `[x1, y1, x2, y2]` per frame |

## API

- `save_shot(...)` writes the record files and inserts a catalog row
- `load_shot(shot_id, run_id=None, ...)` loads the latest run when `run_id` is omitted
- `list_shots(...)` queries the catalog
- `query_records(...)` filters catalog rows by player, source, quality flags, and labels
- `load_shot_tensors(shot_id, run_id=None, ...)` returns pose tensors for one shot
- `load_batch(shot_ids, ...)` returns a list of per-shot tensors with variable `T`
- `as_torch(batch_item)` converts one shot's NumPy arrays to `torch.Tensor`
- `export_split_manifest(path, shot_ids, split_name)` writes JSON without copying videos or arrays

## Dataset tensors

`load_shot_tensors` returns float32 arrays. Preferred keypoints use smoothed arrays when those arrays are present; raw arrays are always included.

| Array | dtype | shape |
|-------|-------|-------|
| `keypoints_3d` | float32 | `[T, 17, 3]` |
| `keypoints_2d` | float32 | `[T, 17, 2]` |
| `scores` | float32 | `[T, 17]` |
| `timestamps` | float32 | `[T]` |
| `keypoints_3d_raw` | float32 | `[T, 17, 3]` |
| `keypoints_2d_raw` | float32 | `[T, 17, 2]` |

`T` is the shot's frame count and may differ across a batch. `load_batch` does not pad.

A split manifest is JSON with `split_name` and a `shots` list. Each entry has `shot_id`, `run_id`, `record_dir`, and `labels`.
