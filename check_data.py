"""Task 0: validate the three extracted datasets from config.yaml."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"


def count_csv_lines(path: Path) -> int:
    if path.stat().st_size == 0:
        return 0
    count = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            count += chunk.count(b"\n")
    return max(0, count - 1)


def directory_csv_files(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() == ".csv"
    )


def unicauca_report(dataset: dict) -> dict:
    folder = Path(dataset["path"])
    csv_files = directory_csv_files(folder)
    if not csv_files:
        archive = Path(dataset["zip_fallback"])
        if not archive.is_file():
            return {"folder_exists": folder.is_dir(), "file_count": 0, "row_count": 0,
                    "netflix": 0, "youtube": 0, "ok": False}
        with zipfile.ZipFile(archive) as z:
            members = [i for i in z.infolist() if i.filename.lower().endswith(".csv")]
            if not members:
                return {"folder_exists": folder.is_dir(), "file_count": 0, "row_count": 0,
                        "netflix": 0, "youtube": 0, "ok": False}
            member = members[0]
            row_count = 0
            netflix = 0
            youtube = 0
            with z.open(member) as stream:
                for chunk in pd.read_csv(stream, chunksize=100_000, low_memory=False):
                    labels = chunk["web_service"].astype("string").str.strip()
                    row_count += len(chunk)
                    netflix += int(labels.str.lower().eq("netflix").sum())
                    youtube += int(labels.str.lower().eq("youtube").sum())
            return {
                "folder_exists": True,
                "file_count": 1,
                "row_count": row_count,
                "netflix": netflix,
                "youtube": youtube,
                "ok": row_count > 0 and netflix > 0 and youtube > 0,
            }

    csv_file = csv_files[0]
    row_count = 0
    netflix = 0
    youtube = 0
    for chunk in pd.read_csv(csv_file, chunksize=100_000, low_memory=False):
        labels = chunk["web_service"].astype("string").str.strip()
        row_count += len(chunk)
        netflix += int(labels.str.lower().eq("netflix").sum())
        youtube += int(labels.str.lower().eq("youtube").sum())
    return {
        "folder_exists": folder.is_dir(),
        "file_count": len(csv_files),
        "row_count": row_count,
        "netflix": netflix,
        "youtube": youtube,
        "ok": folder.is_dir() and row_count > 0 and netflix > 0 and youtube > 0,
    }


def utmobile_report(dataset: dict) -> dict:
    folder = Path(dataset["path"])
    csv_files = directory_csv_files(folder)
    if not csv_files:
        return {"folder_exists": folder.is_dir(), "file_count": 0, "row_count": 0,
                "netflix": 0, "youtube": 0, "ok": False}

    row_count = 0
    netflix = 0
    youtube = 0
    for csv_file in csv_files:
        name = csv_file.stem.lower()
        rows = count_csv_lines(csv_file)
        row_count += rows
        if name.startswith("netflix"):
            netflix += rows
        elif name.startswith("youtube"):
            youtube += rows
    return {
        "folder_exists": folder.is_dir(),
        "file_count": len(csv_files),
        "row_count": row_count,
        "netflix": netflix,
        "youtube": youtube,
        "ok": folder.is_dir() and row_count > 0 and netflix > 0 and youtube > 0,
    }


def fiveg_report(dataset: dict) -> dict:
    folder = Path(dataset["path"])
    csv_files = directory_csv_files(folder)
    if not csv_files:
        return {"folder_exists": folder.is_dir(), "file_count": 0, "row_count": 0,
                "netflix": 0, "youtube": 0, "ok": False}

    row_count = 0
    netflix = 0
    youtube = 0
    for csv_file in csv_files:
        rows = count_csv_lines(csv_file)
        row_count += rows
        parent = csv_file.parent.name.lower()
        if parent == "netflix":
            netflix += rows
        elif parent in {"youtube", "youtube_live"}:
            youtube += rows
    return {
        "folder_exists": folder.is_dir(),
        "file_count": len(csv_files),
        "row_count": row_count,
        "netflix": netflix,
        "youtube": youtube,
        "ok": folder.is_dir() and row_count > 0 and netflix > 0 and youtube > 0,
    }


def unicauca_raw_labels(dataset: dict) -> tuple[list[str], list[str]]:
    folder = Path(dataset["path"])
    csv_files = directory_csv_files(folder)
    if csv_files:
        csv_file = csv_files[0]
        netflix_values: set[str] = set()
        youtube_values: set[str] = set()
        for chunk in pd.read_csv(csv_file, chunksize=100_000, low_memory=False):
            labels = chunk["web_service"].astype("string").str.strip().fillna("")
            netflix_values.update(labels[labels.str.lower().eq("netflix")].unique())
            youtube_values.update(labels[labels.str.lower().eq("youtube")].unique())
        return sorted(netflix_values), sorted(youtube_values)

    archive = Path(dataset["zip_fallback"])
    if not archive.is_file():
        return [], []
    with zipfile.ZipFile(archive) as z:
        member = next(i for i in z.infolist() if i.filename.lower().endswith(".csv"))
        with z.open(member) as stream:
            netflix_values = set()
            youtube_values = set()
            for chunk in pd.read_csv(stream, chunksize=100_000, low_memory=False):
                labels = chunk["web_service"].astype("string").str.strip().fillna("")
                netflix_values.update(labels[labels.str.lower().eq("netflix")].unique())
                youtube_values.update(labels[labels.str.lower().eq("youtube")].unique())
    return sorted(netflix_values), sorted(youtube_values)


def utmobile_flow_groups(dataset: dict) -> tuple[int, int]:
    folder = Path(dataset["path"])
    netflix = 0
    youtube = 0
    for csv_file in directory_csv_files(folder):
        name = csv_file.stem.lower()
        if name.startswith("netflix"):
            netflix += 1
        elif name.startswith("youtube"):
            youtube += 1
    return netflix, youtube


def fiveg_flow_groups(dataset: dict) -> tuple[int, int]:
    folder = Path(dataset["path"])
    netflix = 0
    youtube = 0
    for csv_file in directory_csv_files(folder):
        parent = csv_file.parent.name.lower()
        if parent == "netflix":
            netflix += 1
        elif parent in {"youtube", "youtube_live"}:
            youtube += 1
    return netflix, youtube


def main() -> int:
    with CONFIG_PATH.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)

    reports = {
        "Unicauca": unicauca_report(config["datasets"]["unicauca"]),
        "UTMobileNet2021": utmobile_report(config["datasets"]["utmobil"] if "utmobil" in config["datasets"] else config["datasets"]["utmobile"]),
        "5G_Traffic_Datasets": fiveg_report(config["datasets"]["5g"]),
    }
    lines = []
    for name, report in reports.items():
        state = "OK" if report["ok"] else "FAIL"
        lines.append(
            f"{name}: folder_exists={report['folder_exists']} "
            f"file_count={report['file_count']} row_count={report['row_count']} "
            f"netflix={report['netflix']} youtube={report['youtube']} {state}"
        )
    output = "\n".join(lines) + "\n"
    sys.stdout.write(output)

    destination = ROOT / "results-final" / "phase0"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "check_data.txt").write_text(output, encoding="utf-8")

    netflix_raw, youtube_raw = unicauca_raw_labels(config["datasets"]["unicauca"])
    ut_netflix_groups, ut_youtube_groups = utmobile_flow_groups(
        config["datasets"]["utmobile"]
    )
    fiveg_netflix_groups, fiveg_youtube_groups = fiveg_flow_groups(
        config["datasets"]["5g"]
    )
    label_lines = [
        "Unicauca:",
        f"  raw labels mapped to netflix: {netflix_raw}",
        f"  raw labels mapped to youtube: {youtube_raw}",
        "UTMobileNet2021:",
        "  raw label convention: filename prefix netflix/youtube",
        f"  netflix session/file groups: {ut_netflix_groups}",
        f"  youtube session/file groups: {ut_youtube_groups}",
        f"  risk: {'YES' if min(ut_netflix_groups, ut_youtube_groups) < 50 else 'NO'}",
        "5G_Traffic_Datasets:",
        "  raw label convention: parent directory Netflix/YouTube/YouTube_Live",
        f"  netflix session/file groups: {fiveg_netflix_groups}",
        f"  youtube session/file groups including YouTube_Live: {fiveg_youtube_groups}",
        f"  risk: {'YES' if min(fiveg_netflix_groups, fiveg_youtube_groups) < 50 else 'NO'}",
    ]
    label_output = "\n".join(label_lines) + "\n"
    (destination / "label_map_and_flow_counts.txt").write_text(
        label_output,
        encoding="utf-8",
    )
    sys.stdout.write(label_output)

    return 0 if all(report["ok"] for report in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
