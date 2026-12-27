"""Unit tests for rep_counter.py using real COCO-17 responses from /v1/pose/image.

Run: python3 -m unittest discover -s tests -v
"""
import json, math, os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rep_counter as rc  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load(name):
    with open(os.path.join(FIX, name)) as fh:
        return json.load(fh)


def person_with_knee(angle_deg, person_id=0):
    """Synthetic side-view person whose knee angle (hip-knee-ankle) is exactly angle_deg."""
    knee = (400.0, 500.0)
    hip = (400.0, 350.0)  # thigh straight up
    rad = math.radians(angle_deg)
    ankle = (knee[0] + 150 * math.sin(rad), knee[1] - 150 * math.cos(rad))
    kps = []
    for side, dx in (("left", -10), ("right", 10)):
        for name, (x, y) in (("shoulder", (400, 200)), ("elbow", (450, 260)), ("wrist", (500, 260)),
                             ("hip", hip), ("knee", knee), ("ankle", ankle)):
            kps.append({"name": f"{side}_{name}", "x": x + dx, "y": y, "confidence": 0.9})
    for name in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"):
        kps.append({"name": name, "x": 400.0, "y": 150.0, "confidence": 0.9})
    return {"id": person_id, "bbox": [300.0, 100.0, 560.0, 700.0], "score": 0.9, "keypoints": kps}


class AngleTest(unittest.TestCase):
    def test_joint_angle_geometry(self):
        self.assertAlmostEqual(rc.joint_angle((0, 1), (0, 0), (1, 0)), 90.0)
        self.assertAlmostEqual(rc.joint_angle((0, 1), (0, 0), (0, -1)), 180.0)
        self.assertAlmostEqual(rc.joint_angle((1, 0), (0, 0), (1, 0)), 0.0)
        self.assertIsNone(rc.joint_angle((0, 0), (0, 0), (1, 0)))

    def test_synthetic_knee_angles_are_accurate(self):
        for target in (45, 70, 90, 120, 160, 178):
            a = rc.frame_angles(person_with_knee(target))
            self.assertAlmostEqual(a["left_knee_deg"], target, delta=0.1)
            self.assertAlmostEqual(a["right_knee_deg"], target, delta=0.1)

    def test_real_squat_response_knee_angles(self):
        person = load("squat.json")["people"][0]
        self.assertEqual(len(person["keypoints"]), 17)
        a = rc.frame_angles(person)
        # Independently computed from the fixture coordinates.
        self.assertAlmostEqual(a["left_knee_deg"], 68.0, delta=0.5)
        self.assertAlmostEqual(a["right_knee_deg"], 66.4, delta=0.5)
        self.assertAlmostEqual(a["left_hip_deg"], 65.1, delta=0.5)
        self.assertAlmostEqual(a["right_hip_deg"], 67.4, delta=0.5)
        self.assertAlmostEqual(a["left_elbow_deg"], 169.9, delta=0.5)
        self.assertAlmostEqual(a["right_elbow_deg"], 165.6, delta=0.5)
        self.assertLess(rc.knee_angle(a), 100.0)

    def test_real_runner_response_has_all_six_angles(self):
        a = rc.frame_angles(load("runner.json")["people"][0])
        self.assertEqual(len(a), 6)
        self.assertTrue(all(v is not None and 0 <= v <= 180 for v in a.values()))

    def test_missing_keypoint_gives_none(self):
        p = person_with_knee(90)
        for kp in p["keypoints"]:
            if kp["name"] == "left_ankle":
                kp["confidence"] = 0.05
        a = rc.frame_angles(p)
        self.assertIsNone(a["left_knee_deg"])
        self.assertAlmostEqual(rc.knee_angle(a), 90.0, delta=0.1)


class RepCountTest(unittest.TestCase):
    def squat_cycle(self):
        return [175, 150, 120, 95, 80, 95, 125, 155, 170]

    def test_counts_three_reps(self):
        seq = [175] + self.squat_cycle() * 3
        self.assertEqual(rc.count_reps(seq), 3)

    def test_partial_squat_not_counted(self):
        self.assertEqual(rc.count_reps([175, 150, 130, 115, 130, 160, 175]), 0)

    def test_jitter_around_threshold_not_double_counted(self):
        seq = [175, 95, 158, 162, 158, 161, 170, 95, 170]
        self.assertEqual(rc.count_reps(seq), 2)

    def test_incomplete_rep_not_counted_and_none_skipped(self):
        self.assertEqual(rc.count_reps([175, 90, None, 85, None]), 0)

    def test_custom_thresholds(self):
        seq = [175, 130, 175]
        self.assertEqual(rc.count_reps(seq), 0)
        self.assertEqual(rc.count_reps(seq, down_angle=140, up_angle=170), 1)

    def test_reps_from_synthetic_video_frames(self):
        angles = [rc.knee_angle(rc.frame_angles(person_with_knee(a))) for a in [175] + self.squat_cycle() * 2]
        self.assertEqual(rc.count_reps(angles), 2)
        self.assertAlmostEqual(min(angles), 80.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
