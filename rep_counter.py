#!/usr/bin/env python3
"""Zero-GPU squat / rep counter and joint-angle analysis for fitness and rehab clips.

Sends a clip (<= 30 s) to POST https://api.aivideoanalysis.com/v1/pose/video, or one image
(--image) to /v1/pose/image, then computes knee, hip, and elbow angles from the 17 COCO
keypoints and counts squat reps with configurable thresholds.
"""
import argparse, json, math, mimetypes, os, sys

import requests

API_BASE = "https://api.aivideoanalysis.com/v1/pose"
MIN_CONFIDENCE = 0.3  # keypoints below this confidence are ignored
JOINTS = {"knee": ("hip", "knee", "ankle"), "hip": ("shoulder", "hip", "knee"), "elbow": ("shoulder", "elbow", "wrist")}


def joint_angle(a, b, c):
    """Angle in degrees at point b, formed by points a-b-c (180 = straight limb)."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*v1) * math.hypot(*v2)
    if norm == 0:
        return None
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / norm
    return round(math.degrees(math.acos(max(-1.0, min(1.0, cos)))), 1)


def frame_angles(person):
    """Left/right knee, hip, and elbow angles for one person, e.g. {"left_knee_deg": 68.0, ...}."""
    kps = {kp["name"]: kp for kp in person.get("keypoints", [])
           if kp.get("confidence", 0) >= MIN_CONFIDENCE}
    angles = {}
    for side in ("left", "right"):
        for joint, (p, q, r) in JOINTS.items():
            pts = [kps.get(f"{side}_{n}") for n in (p, q, r)]
            angles[f"{side}_{joint}_deg"] = joint_angle(
                *[(k["x"], k["y"]) for k in pts]) if all(pts) else None
    return angles


def knee_angle(angles):
    """Mean of the visible knee angles (falls back to whichever side is visible)."""
    vals = [v for v in (angles["left_knee_deg"], angles["right_knee_deg"]) if v is not None]
    return sum(vals) / len(vals) if vals else None


def count_reps(knee_angles, down_angle=100.0, up_angle=160.0):
    """Count squat reps with a two-threshold state machine.
    A rep STARTS when the knee angle drops to <= down_angle (bottom of the squat) and
    COMPLETES when it rises back to >= up_angle (standing). The gap between the thresholds
    stops jitter around one threshold from double-counting."""
    reps, state = 0, "up"
    for angle in knee_angles:
        if angle is None:
            continue
        if state == "up" and angle <= down_angle:
            state = "down"
        elif state == "down" and angle >= up_angle:
            reps, state = reps + 1, "up"
    return reps


def call_api(path, api_key, fps=None):
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as fh:
        resp = requests.post(API_BASE + ("/image" if fps is None else f"/video?fps={fps}"),
                             data=fh.read(), timeout=120,
                             headers={"Authorization": "Bearer " + api_key, "Content-Type": mime})
    if resp.status_code != 200:
        sys.exit(f"API HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="MP4/MOV/WebM clip, max 30 s and 25 MB")
    src.add_argument("--image", help="single JPEG/PNG/WebP image (angles only, no rep count)")
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second to analyze, 0.5-10 (default 5)")
    ap.add_argument("--down-angle", type=float, default=100.0, help="knee angle at/below which a squat counts as down")
    ap.add_argument("--up-angle", type=float, default=160.0, help="knee angle at/above which the lifter is standing")
    ap.add_argument("--per-frame", action="store_true", help="include per-frame angles in the JSON output")
    args = ap.parse_args()

    api_key = os.environ.get("AIVA_API_KEY")
    if not api_key:
        sys.exit("Set AIVA_API_KEY (get a key at https://aivideoanalysis.com/?ref=github-reps)")

    if args.image:
        result = call_api(args.image, api_key)
        frames = [{"timestamp_sec": 0.0, "people": result.get("people", [])}]
    else:
        result = call_api(args.video, api_key, fps=args.fps)
        frames = result.get("frames", [])

    # Track the most confident person in each sampled frame.
    timeline = []
    for frame in frames:
        people = sorted(frame.get("people", []), key=lambda p: p.get("score", 0), reverse=True)
        if people:
            timeline.append({"timestamp_sec": frame.get("timestamp_sec"), **frame_angles(people[0])})

    knees = [knee_angle(a) for a in timeline]
    visible = [k for k in knees if k is not None]
    summary = {
        "reps": None if args.image else count_reps(knees, args.down_angle, args.up_angle),
        "min_knee_angle_deg": round(min(visible), 1) if visible else None,
        "max_knee_angle_deg": round(max(visible), 1) if visible else None,
        "frames_analyzed": len(timeline),
        "duration_sec": result.get("duration_sec"),
        "processing_ms": result.get("processing_ms"),
        "cost_usd": result.get("cost_usd"),
    }
    if args.image and timeline:
        summary["angles"] = {k: v for k, v in timeline[0].items() if k != "timestamp_sec"}
    if args.per_frame:
        summary["frames"] = timeline
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
