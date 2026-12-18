import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from utils.preprocess import (
    common_feature_columns,
    create_feature_transformer,
    load_traffic_dataset,
)


class LoadTrafficDatasetTests(unittest.TestCase):
    def test_loads_packet_capture_and_derives_features(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "capture.csv"
            pd.DataFrame(
                {
                    "No.": [1, 2, 3],
                    "Time": [0.0, 0.25, 0.5],
                    "Protocol": ["TCP", "UDP", "TCP"],
                    "Length": [100, 200, 150],
                }
            ).to_csv(csv_path, index=False)

            dataset = load_traffic_dataset(
                "capture",
                csv_path,
                label_source="column",
                label_column="protocol",
                max_rows_per_class=2,
                chunk_size=2,
            )

        self.assertEqual(dataset.labels.tolist(), ["TCP", "UDP", "TCP"])
        self.assertNotIn("protocol", dataset.features.columns)
        self.assertIn("Length", dataset.features.columns)
        self.assertTrue(
            np.allclose(
                dataset.features["inter_arrival_seconds"], [0.0, 0.25, 0.25]
            )
        )

    def test_loads_zip_and_maps_parent_directory_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "traffic.zip"
            csv_contents = (
                "No.,Time,Protocol,Length\n"
                "1,2026-01-01 00:00:00,TCP,100\n"
                "2,2026-01-01 00:00:01,UDP,200\n"
            )
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("category_a/app_a/part.csv", csv_contents)

            dataset = load_traffic_dataset(
                "5G",
                archive_path,
                label_source="parent_directory",
                label_map={"app_a": "video"},
                chunk_size=1,
            )

        self.assertEqual(dataset.labels.tolist(), ["video", "video"])
        self.assertIn("protocol", dataset.features.columns)
        self.assertTrue(
            np.allclose(dataset.features["inter_arrival_seconds"], [0.0, 1.0])
        )

    def test_loads_headerless_tab_separated_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            capture_directory = Path(temporary_directory) / "capture"
            capture_directory.mkdir()
            csv_path = capture_directory / "capture.tsv"
            csv_path.write_text(
                "Jun 21, 2022 00:03:06.471027000 KST\t"
                "10.0.0.1\t10.0.0.2\t60\n"
                "Jun 21, 2022 00:03:07.471027000 KST\t"
                "10.0.0.2\t10.0.0.1\t90\n",
                encoding="utf-8",
            )

            dataset = load_traffic_dataset(
                "headerless",
                csv_path,
                label_source="parent_directory",
                chunk_size=1,
            )

        self.assertEqual(dataset.labels.tolist(), ["capture"] * 2)
        self.assertEqual(dataset.features["Length"].tolist(), [60.0, 90.0])
        self.assertTrue(
            np.allclose(dataset.features["inter_arrival_seconds"], [0.0, 1.0])
        )

    def test_rejects_missing_label_column(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "capture.csv"
            pd.DataFrame({"Length": [100]}).to_csv(csv_path, index=False)

            with self.assertRaisesRegex(ValueError, "Label column"):
                load_traffic_dataset("capture", csv_path, label_column="label")

    def test_derives_canonical_packet_features_and_filename_app_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "mobile.zip"
            csv_contents = (
                "Unnamed: 0,frame.number,frame.time,frame.len,ip.proto,location\n"
                "0,1,Apr 30 2019 19:07:17.184823000 CDT,886,6.0,EER\n"
                "1,2,Apr 30 2019 19:07:17.207030000 CDT,68,17.0,EER\n"
            )
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "UTMobileNet2021/Data/youtube_man-watch_1.csv",
                    csv_contents,
                )

            dataset = load_traffic_dataset(
                "UT",
                archive_path,
                label_source="filename_app",
                label_map={"youtube": "youtube"},
                chunk_size=1,
            )

        self.assertEqual(dataset.labels.tolist(), ["youtube", "youtube"])
        self.assertIn("packet_length", dataset.features.columns)
        self.assertIn("inter_arrival_seconds", dataset.features.columns)
        self.assertIn("protocol", dataset.features.columns)


class FeatureTransformTests(unittest.TestCase):
    def test_fit_source_transform_and_unknown_target_category(self) -> None:
        source = pd.DataFrame(
            {"Length": [100.0, 200.0, np.nan], "protocol": ["TCP", "UDP", "TCP"]}
        )
        target = pd.DataFrame({"Length": [300.0], "protocol": ["SCTP"]})
        transformer = create_feature_transformer(["Length"], ["protocol"])

        source_values = transformer.fit_transform(source)
        target_values = transformer.transform(target)

        self.assertEqual(source_values.shape[1], target_values.shape[1])
        self.assertEqual(source_values.shape, (3, 3))
        self.assertEqual(target_values.shape, (1, 3))
        self.assertTrue(np.isfinite(source_values).all())

    def test_detects_common_columns_and_types(self) -> None:
        source = type(
            "Dataset",
            (),
            {
                "features": pd.DataFrame(
                    {"Length": [1], "inter_arrival_seconds": [0.0], "protocol": ["TCP"]}
                )
            },
        )()
        target = type(
            "Dataset",
            (),
            {
                "features": pd.DataFrame(
                    {"Length": [2], "inter_arrival_seconds": [1.0], "protocol": ["UDP"]}
                )
            },
        )()

        numeric, categorical = common_feature_columns([source, target])

        self.assertEqual(numeric, ["Length", "inter_arrival_seconds"])
        self.assertEqual(categorical, ["protocol"])


if __name__ == "__main__":
    unittest.main()
