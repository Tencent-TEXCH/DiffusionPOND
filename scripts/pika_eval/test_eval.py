import copy
import json
import tempfile
import unittest
from pathlib import Path

from config import aligned_frames, file_hash, initialize, load_config, reusable
from score import aggregate, validate_backend, SCORING_REVISION


class EvaluationTest(unittest.TestCase):
    def test_scoring_backend_rejects_old_or_cache_enabled_service(self):
        health = dict(status="healthy", reward_protocol="va_judger_bi033_avfix_v1",
                      scoring_revision=SCORING_REVISION, prefix_caching=False,
                      batch_invariant=True)
        validate_backend(health)
        for field, value in [("scoring_revision", None), ("prefix_caching", True),
                             ("batch_invariant", False)]:
            with self.assertRaises(ValueError):
                validate_backend({**health, field: value})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "prompts.json").write_text(
            json.dumps([{"prompt_av": "A dog barking."}])
        )
        self.config = dict(
            output="out",
            prompts="prompts.json",
            checkpoint="ckpt",
            snapshot="model",
            sampling={},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        return load_config(path)

    def test_native_and_short_schedules(self):
        c = self.load()
        self.assertEqual(c["sampling"]["actual_frames"], 124)
        self.assertEqual(aligned_frames(124), 124)
        self.config["sampling"] = {"steps": 2, "frames": 124}
        c = self.load()
        self.assertEqual(c["sampling"]["schedule"], [1, 0.75, 0])
        self.config["sampling"]["steps"] = 4
        with self.assertRaises(ValueError):
            self.load()

    def test_delivery_trim_is_fingerprinted(self):
        original = self.load()["fingerprint"]
        self.config["sampling"]["trim_to_requested"] = True
        c = self.load()
        self.assertEqual(c["sampling"]["actual_frames"], 124)
        self.assertEqual(c["sampling"]["requested_frames"], 120)
        self.assertNotEqual(c["fingerprint"], original)

    def test_changed_parameters_cannot_reuse_output(self):
        initialize(self.load())
        self.config["sampling"]["width"] = 256
        with self.assertRaises(ValueError):
            initialize(self.load())

    def test_reject_unsupported_duration(self):
        self.config["sampling"] = {"frames": 22}
        with self.assertRaises(ValueError):
            self.load()
        self.config["sampling"] = {"seconds": 15}
        self.assertEqual(self.load()["sampling"]["actual_frames"], 362)

    def test_reject_unsupported_spatial_alignment(self):
        self.config["sampling"] = {"height": 144}
        with self.assertRaises(ValueError):
            self.load()

    def test_native_fps_and_unknown_options(self):
        self.config["sampling"] = {"fps": 30}
        with self.assertRaises(ValueError):
            self.load()
        self.config["sampling"] = {"video_shift": 5}
        with self.assertRaises(ValueError):
            self.load()

    def test_media_corruption_rejected(self):
        video = self.root / "test.mp4"
        video.write_bytes(b"original")
        case = {"id": "a"}
        video.with_suffix(".json").write_text(
            json.dumps(dict(case=case, fingerprint="x", sha256=file_hash(video)))
        )
        self.assertTrue(reusable(video, "x", case))
        video.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            reusable(video, "x", case)

    def test_bidirectional_position_mapping(self):
        pairs = [{"id": "forward"}, {"id": "reverse"}]
        answer = {
            "status": "success",
            "results": [
                {
                    "id": "forward",
                    "dimension_scores": {k: {"1": 8, "2": 4} for k in "ABCDE"},
                },
                {
                    "id": "reverse",
                    "dimension_scores": {k: {"1": 6, "2": 10} for k in "ABCDE"},
                },
            ],
        }
        scores = aggregate(answer, pairs)
        self.assertAlmostEqual(scores["baseline"]["combined"], 0.9)
        self.assertAlmostEqual(scores["trained"]["combined"], 0.5)
        bad = copy.deepcopy(answer)
        bad["results"].reverse()
        with self.assertRaises(ValueError):
            aggregate(bad, pairs)
        bad = copy.deepcopy(answer)
        bad["results"][0]["dimension_scores"]["A"]["1"] = float("nan")
        with self.assertRaises(ValueError):
            aggregate(bad, pairs)


if __name__ == "__main__":
    unittest.main()
