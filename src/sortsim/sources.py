"""Where the real photographs come from, and what was turned down.

A sorting line cannot be built on data whose licence does not permit it, so
every candidate was checked for a declared licence before anything was
downloaded, and the ones that failed are listed here with the reason rather
than quietly dropped.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[2] / "data"
SERVER = "https://datasets-server.huggingface.co"


@dataclass(frozen=True)
class Source:
    """One real-photograph dataset."""

    name: str
    dataset: str
    config: str
    split: str
    rows: int
    label_field: str
    labels: tuple[str, ...]
    licence: str
    why: str


SOURCES: dict[str, Source] = {
    "grade": Source(
        name="grade",
        dataset="Project-AgML/AFruitDB_fruit_grade_classification",
        config="default",
        split="train",
        rows=3167,
        label_field="label",
        labels=("1st-grade", "2nd-grade", "3rd-grade"),
        licence="CC BY 4.0",
        why=(
            "Real fruit photographed and graded into three classes. The task a "
            "packhouse actually performs, and the one this project has to reach "
            "without being shown a single real training image."
        ),
    ),
    "citrus": Source(
        name="citrus",
        dataset="Project-AgML/citrus_fruit_variety_classification",
        config="raw",
        split="train",
        rows=1379,
        label_field="label",
        labels=("murcott", "ponkan", "tangerine", "tankan"),
        licence="CC BY 4.0",
        why=(
            "Real citrus of four varieties. A second, differently photographed "
            "domain, used to ask whether a renderer tuned for one fruit "
            "transfers to another rather than to assume it."
        ),
    ),
}

REJECTED: dict[str, str] = {
    "Project-AgML/FruitVision_quality_classification": (
        "CC BY-NC-ND 4.0. No derivatives, and non-commercial: a KTP is "
        "commercial work, so this cannot be used however convenient it is."
    ),
    "Genius-Society/fruit_quality": (
        "CC BY-NC-ND 4.0, for the same reason."
    ),
    "jiwon-ryu/apple-defect-images": (
        "CC BY 4.0 and relevant, but the repository holds no data files at "
        "all - only a README. Listed so the next person does not spend an "
        "afternoon finding that out."
    ),
    "LivingOptics/hyperspectral-fruit": (
        "Licence given only as 'other' with no terms stated. Treated as "
        "unusable rather than assumed permissive."
    ),
    "menasi11/fruit-classification": (
        "No licence declared. Absence of a licence is not permission."
    ),
}


def _get(url: str, params: dict, tries: int = 6) -> dict:
    """GET with backoff, and a smaller bite when the server says the bite is too big.

    The rows endpoint answers 422 when the page of rows it is asked for would
    be too large to serve - which depends on how big the images are, not on
    how many rows were requested, so the same page size works for one dataset
    and fails for the next. Halving the request on a 422 is the fix; giving up
    and hard-coding a tiny page size for everything would make the download of
    a large source take all afternoon.
    """
    params = dict(params)
    wait = 1.0
    for attempt in range(tries):
        response = requests.get(url, params=params, timeout=60)
        if response.status_code == 200:
            return response.json()
        if response.status_code == 422 and params.get("length", 1) > 1:
            params["length"] = max(1, params["length"] // 2)
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            time.sleep(wait)
            wait *= 2
            continue
        response.raise_for_status()
    raise RuntimeError(f"gave up on {url}")


def fetch(name: str, *, batch: int = 100) -> Path:
    """Download one source's images and labels into ``data/<name>/``.

    Returns the directory. Already-downloaded sources are left alone, so this
    is safe to call repeatedly.
    """
    source = SOURCES[name]
    directory = DATA / name
    done = directory / "complete.txt"
    if done.exists():
        return directory
    (directory / "images").mkdir(parents=True, exist_ok=True)

    labels: list[str] = []
    offset = 0
    while offset < source.rows:
        page = _get(
            f"{SERVER}/rows",
            {
                "dataset": source.dataset,
                "config": source.config,
                "split": source.split,
                "offset": offset,
                "length": min(batch, source.rows - offset),
            },
        )
        rows = page.get("rows", [])
        if not rows:
            break
        batch = max(1, len(rows))
        for item in rows:
            index = item["row_idx"]
            row = item["row"]
            target = directory / "images" / f"{index:06d}.jpg"
            if not target.exists():
                url = row["image"]["src"]
                blob = requests.get(url, timeout=120)
                blob.raise_for_status()
                target.write_bytes(blob.content)
            labels.append(f"{index:06d}\t{row[source.label_field]}")
        offset += len(rows)

    (directory / "labels.tsv").write_text("\n".join(labels) + "\n")
    done.write_text(f"{len(labels)} images\n")
    return directory


def labels_of(name: str) -> list[tuple[str, int]]:
    """The (image stem, label index) pairs for a downloaded source."""
    source = SOURCES[name]
    rows = (DATA / name / "labels.tsv").read_text().strip().splitlines()
    out = []
    for row in rows:
        stem, label = row.split("\t")
        out.append((stem, int(label)))
    return out


def available(name: str) -> bool:
    """Whether a source has finished downloading."""
    return (DATA / name / "complete.txt").exists()


def fetch_all() -> dict[str, int]:
    """Download every source. Returns how many images each ended up with."""
    counts = {}
    for name in SOURCES:
        fetch(name)
        counts[name] = len(labels_of(name))
    return counts
