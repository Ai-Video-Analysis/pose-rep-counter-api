# Pose Rep Counter API

Zero-GPU squat / rep counter and joint-angle analysis for fitness and rehab clips.
Send a short video to the [AI Video Analysis pose API](https://aivideoanalysis.com/?ref=github-reps),
get 17 COCO keypoints per sampled frame, and compute knee, hip, and elbow angles plus a squat rep count.
A single image (`--image`) is analyzed through `/v1/pose/image`.

No GPU, no model downloads, no CUDA. MIT licensed. Only `requests` is required.

## Quickstart

```bash
pip install -r requirements.txt && export AIVA_API_KEY=ava_live_your_key_here && python3 rep_counter.py --image tests/fixtures/demo-squat.jpg
```

Get an API key at [aivideoanalysis.com](https://aivideoanalysis.com/?ref=github-reps) (prepaid credits, no subscription).

Video clip (MP4, MOV, or WebM, max 30 seconds and 25 MB):

```bash
python3 rep_counter.py --video squats.mp4 --fps 5 --per-frame
python3 rep_counter.py --video rehab-set.mp4 --down-angle 110 --up-angle 165
```

## Sample output

Single image (`--image tests/fixtures/demo-squat.jpg`):

```json
{
  "reps": null,
  "min_knee_angle_deg": 67.2,
  "max_knee_angle_deg": 67.2,
  "frames_analyzed": 1,
  "duration_sec": null,
  "processing_ms": 85,
  "cost_usd": 0.01,
  "angles": {
    "left_knee_deg": 68.0,
    "left_hip_deg": 65.1,
    "left_elbow_deg": 169.9,
    "right_knee_deg": 66.4,
    "right_hip_deg": 67.4,
    "right_elbow_deg": 165.6
  }
}
```

Video (`--video squats.mp4 --per-frame`):

```json
{
  "reps": 3,
  "min_knee_angle_deg": 78.4,
  "max_knee_angle_deg": 176.2,
  "frames_analyzed": 40,
  "duration_sec": 8.0,
  "processing_ms": 1410,
  "cost_usd": 0.24,
  "frames": [
    {"timestamp_sec": 0.0, "left_knee_deg": 175.1, "left_hip_deg": 170.3, "left_elbow_deg": 88.0, "right_knee_deg": 176.0, "right_hip_deg": 171.2, "right_elbow_deg": 90.4}
  ]
}
```

(The video example is illustrative; `processing_ms` and per-frame angles vary per clip.)

## How angles and reps are computed

Each joint angle is the angle at the middle keypoint, in degrees (180 = straight limb):

| Angle | Keypoints |
| --- | --- |
| knee | hip -> knee -> ankle |
| hip | shoulder -> hip -> knee |
| elbow | shoulder -> elbow -> wrist |

Left and right sides are computed separately. Keypoints with confidence below 0.3 are ignored.
The rep counter uses the mean of the visible knee angles and a two-threshold state machine:

- a rep **starts** when the knee angle drops to `<= --down-angle` (default 100, bottom of the squat);
- a rep **completes** when the knee angle rises back to `>= --up-angle` (default 160, standing).

The gap between the two thresholds prevents jitter from double-counting, and partial squats that never
reach `--down-angle` are not counted. The most confident person in each frame is tracked.

## Cost

| Request | Price |
| --- | --- |
| `POST /v1/pose/image` | $0.01 per image |
| `POST /v1/pose/video` | $0.03 per second of video, billed in whole seconds rounded up |

Examples: a 10 s clip costs $0.30, a 30 s clip (the maximum) costs $0.90, and 100 single-image checks cost $1.00.
`--fps` (0.5 to 10, default 5) controls how many frames per second are analyzed and does not change the price,
which is based on clip duration.

## API response fields used

`POST https://api.aivideoanalysis.com/v1/pose/video?fps=5` with raw video bytes and
`Authorization: Bearer $AIVA_API_KEY` returns:

```json
{
  "model": "rtmpose-coco17",
  "duration_sec": 8.0,
  "billed_sec": 8,
  "fps_sampled": 5,
  "frames_processed": 40,
  "width": 1280,
  "height": 720,
  "frames": [
    {
      "frame_index": 0,
      "timestamp_sec": 0.0,
      "people": [
        {
          "id": 0,
          "bbox": [22.85, 31.26, 863.89, 863.24],
          "score": 0.8461,
          "keypoints": [{"name": "nose", "x": 465.27, "y": 170.74, "confidence": 0.9818}, "... 16 more"]
        }
      ]
    }
  ],
  "processing_ms": 1410,
  "cost_usd": 0.24,
  "request_id": "..."
}
```

`/v1/pose/image` returns the same `people` array at the top level, plus `width`, `height`,
`processing_ms`, and `cost_usd`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use real API responses saved in `tests/fixtures/` and need no API key or network.

## License

MIT. See [LICENSE](LICENSE).
