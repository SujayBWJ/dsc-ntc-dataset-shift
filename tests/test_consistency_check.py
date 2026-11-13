import json
import tempfile
import unittest
from pathlib import Path

from xai.consistency_check import compute_top_k_overlap, export_consistency_report


class ComputeTopKOverlapTests(unittest.TestCase):
    def test_computes_ranked_overlap_and_requested_k_denominator(self) -> None:
        source = {"a": 0.9, "b": 0.8, "c": 0.7}
        target = {"b": 0.9, "c": 0.8, "d": 0.7}

        result = compute_top_k_overlap(source, target, k_list=(2, 4))

        self.assertEqual(result["Top_2"]["shared_features"], ["b"])
        self.assertEqual(result["Top_2"]["overlap_percentage"], 50.0)
        self.assertEqual(result["Top_2"]["source_top_k"], ["a", "b"])
        self.assertEqual(result["Top_2"]["target_top_k"], ["b", "c"])
        self.assertEqual(result["Top_4"]["overlap_percentage"], 50.0)

    def test_ties_are_ranked_deterministically(self) -> None:
        result = compute_top_k_overlap(
            {"z": 1.0, "a": 1.0},
            {"a": 1.0, "z": 1.0},
            k_list=(1,),
        )

        self.assertEqual(result["Top_1"]["source_top_k"], ["a"])
        self.assertEqual(result["Top_1"]["target_top_k"], ["a"])

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            compute_top_k_overlap({}, {"a": 1.0}, k_list=(1,))
        with self.assertRaises(ValueError):
            compute_top_k_overlap({"a": 1.0}, {"a": 1.0}, k_list=(0,))
        with self.assertRaises(ValueError):
            compute_top_k_overlap({"a": float("nan")}, {"a": 1.0}, k_list=(1,))

    def test_export_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "nested" / "report.json"
            report = {"target": {"Top_1": {"overlap_percentage": 100.0}}}

            result_path = export_consistency_report(report, output_path)

            self.assertEqual(result_path, output_path)
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
