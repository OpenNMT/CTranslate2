"""Validate measurements before applying release-gate thresholds."""

import contextlib
import io
import unittest
from unittest.mock import patch

import run_gate
from run_gate import judge


class MetricValidationTest(unittest.TestCase):
    def test_invalid_or_missing_metrics_fail_on_either_side(self):
        missing = object()
        valid = {"bleu": 30.0, "tokens_per_sec": 100.0}
        for label in ("baseline", "candidate"):
            for metric in valid:
                for value in (missing, None, "30", True, float("nan"), float("inf")):
                    with self.subTest(label=label, metric=metric, value=value):
                        invalid = dict(valid, **{metric: value})
                        if value is missing:
                            del invalid[metric]
                        base, cand = (invalid, valid) if label == "baseline" else (valid, invalid)
                        with self.assertRaisesRegex(ValueError, f"opus_bleu: {label} metric '{metric}'"):
                            judge("opus_bleu", base, cand)

    def test_wer_tolerance(self):
        for candidate, fails in ((0.20982142857142858, False), (0.22, True)):
            with self.subTest(candidate=candidate):
                results = judge("whisper_wer", {"wer": 0.203125, "rtf_inverse": 100},
                                {"wer": candidate, "rtf_inverse": 100})
                self.assertEqual(results["wer"].failed, fails)

    def test_performance_thresholds_are_relative_and_fail_gate(self):
        for task, metric, quality in (
            ("whisper_wer", "rtf_inverse", {"wer": 0.1}),
            ("opus_bleu", "tokens_per_sec", {"bleu": 30}),
            ("t5gemma_generation", "tokens_per_sec", {}),
        ):
            for baseline in (1, 100):
                for ratio, expected_failure in ((0.8, True), (0.95, False)):
                    with self.subTest(task=task, baseline=baseline, ratio=ratio):
                        results = judge(
                            task, dict(quality, **{metric: baseline}),
                            dict(quality, **{metric: baseline * ratio}))
                        self.assertEqual(results[metric].failed, expected_failure)
                        self.assertTrue(results[metric].performance)

    def test_confirmation_cannot_hide_quality_failures(self):
        for rounds, expected in (
            ([(False, {"tokens_per_sec"}), (False, set())], False),
            ([(False, {"tokens_per_sec"}), (False, {"tokens_per_sec"})], True),
            ([(True, {"tokens_per_sec"}), (False, set())], True),
            ([(False, {"tokens_per_sec"}), (True, set())], True),
            ([(True, set())], True),
            ([(False, set())], False),
        ):
            with self.subTest(rounds=rounds), \
                 patch.object(run_gate, "measure_round", side_effect=rounds) as measure, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_gate.evaluate_task("b", "c", "opus_bleu", 20, "cpu",
                        {"baseline": {}, "candidate": {}}, compute_type="auto"),
                                 expected)
                self.assertEqual(measure.call_count, len(rounds))
                self.assertTrue(all(call.kwargs["compute_type"] == "auto"
                                    for call in measure.call_args_list))

    def test_measurements_preserve_quality_and_ignore_performance_outliers(self):
        for metric, values, expected_quality in (
            ("tokens_per_sec", (100, 100, 1), False),
            ("bleu", (30, 28.9, 30), True),
        ):
            with self.subTest(metric=metric):
                values = iter(values)

                def result(py, *args, **kwargs):
                    metrics = {"bleu": 30, "tokens_per_sec": 100}
                    if py == "c":
                        metrics[metric] = next(values)
                    return metrics

                with patch.object(run_gate, "run_task", side_effect=result) as task, \
                     contextlib.redirect_stdout(io.StringIO()):
                    quality, performance = run_gate.measure_round("b", "c", "opus_bleu", 20, "cpu",
                        {"baseline": {}, "candidate": {}})
                self.assertEqual(quality, expected_quality)
                self.assertEqual(performance, set())
                self.assertEqual([call.args[0] for call in task.call_args_list],
                                 ["b", "c", "c", "b", "b", "c"])

    def test_confirmation_retains_late_quality_failure(self):
        candidates = iter([100, 100, 100, 100, 28])

        def result(py, *args, **kwargs):
            return {"bleu": 30 if py == "b" else next(candidates),
                    "tokens_per_sec": 100}

        with patch.object(run_gate, "run_task", side_effect=result), \
             contextlib.redirect_stdout(io.StringIO()):
            quality, performance = run_gate.measure_round(
                "b", "c", "opus_bleu", 20, "cpu",
                {"baseline": {}, "candidate": {}}, confirmation=True)
        self.assertTrue(quality)
        self.assertEqual(performance, set())


class NoisyRunnerTest(unittest.TestCase):
    def test_spread_raises_relative_thresholds_only(self):
        base = {"wer": 0.1, "rtf_inverse": 100}
        cand = {"wer": 0.125, "rtf_inverse": 85}
        for spreads, perf_fails in ((None, True), ({"rtf_inverse": 0.05}, True),
                                    ({"rtf_inverse": 0.2}, False),
                                    ({"wer": 1.0, "rtf_inverse": 0.2}, False)):
            with self.subTest(spreads=spreads):
                results = judge("whisper_wer", base, cand, spreads)
                self.assertEqual(results["rtf_inverse"].failed, perf_fails)
                self.assertTrue(results["wer"].failed)

    def test_baseline_spread(self):
        self.assertAlmostEqual(run_gate.baseline_spread([90, 100, 110]), 0.2)
        self.assertEqual(run_gate.baseline_spread([60, 100, 160]), run_gate.MAX_SPREAD_THRESHOLD)
        self.assertEqual(run_gate.baseline_spread([0, 0, 0]), 0.0)

    def _round(self, base, cand, confirmation=False):
        base, cand = iter(base), iter(cand)

        def result(py, *args, **kwargs):
            return {"bleu": 30, "tokens_per_sec": next(base if py == "b" else cand)}

        with patch.object(run_gate, "run_task", side_effect=result), \
             contextlib.redirect_stdout(io.StringIO()):
            return run_gate.measure_round("b", "c", "opus_bleu", 20, "cpu",
                                          {"baseline": {}, "candidate": {}},
                                          confirmation=confirmation)[1]

    def test_uses_baseline_spread_applies_only_where_enabled(self):
        # Pairs run b,c / c,b / b,c: baseline 100, 125, 100 (spread 25%); candidate median 85.
        base, cand = (100, 125, 100), (85, 85, 85)
        for enabled, expected in ((False, {"tokens_per_sec"}), (True, set())):
            with self.subTest(enabled=enabled), \
                    patch.object(run_gate, "uses_baseline_spread", return_value=enabled):
                self.assertEqual(self._round(base, cand), expected)
        with patch.object(run_gate, "uses_baseline_spread", return_value=True):
            self.assertEqual(self._round((100, 104, 100), (85, 85, 85)), {"tokens_per_sec"})
            # The confirmation round uses its own five baseline runs.
            self.assertEqual(self._round((100, 100, 120, 100, 100), (85,) * 5, True), set())
            self.assertEqual(self._round((100, 100, 104, 100, 100), (85,) * 5, True),
                             {"tokens_per_sec"})

    def test_repeated_passes_only_for_t5gemma_on_linux_x86_64(self):
        for system, machine, task, expected in (
            ("linux", "x86_64", "t5gemma_generation", 2),
            ("linux", "aarch64", "t5gemma_generation", 1),
            ("win32", "AMD64", "t5gemma_generation", 1),
            ("darwin", "arm64", "t5gemma_generation", 1),
            ("linux", "x86_64", "gemma_generation", 1),
        ):
            with self.subTest(system=system, machine=machine, task=task), \
                    patch.object(run_gate.sys, "platform", system), \
                    patch.object(run_gate.platform, "machine", return_value=machine), \
                    patch.object(run_gate, "call_worker", return_value={}) as worker:
                self.assertEqual(run_gate.measurement_passes(task), expected)
                run_gate.run_task("py", task, 20, "cpu", "m")
                args = worker.call_args.args[1]
                self.assertEqual("--passes" in args, expected != 1)
                if expected != 1:
                    self.assertEqual(args[args.index("--passes") + 1], str(expected))


if __name__ == "__main__":
    unittest.main()
