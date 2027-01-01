"""summarise TtCarH kinetic errors and contrasts on paired simulation seeds"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .settings import MAIN, SEEDS

ROOT: Final = Path(__file__).resolve().parent
METRICS: Final = (
    "step_error_pct",
    "decay_error_pct",
    "population_error_pct",
    "weighting_q_error_pct",
)
ORIGINAL: Final = "original"
LIMIT: Final = 10.0
HIGH: Final = 1.0
COMPARISON: Final = 1.5
QUANTILES: Final = (0.25, 0.5, 0.75)
Values: TypeAlias = NDArray[np.float64]
Row: TypeAlias = dict[str, str | float | int]


class IncompleteComparisonError(ValueError):
    """A comparison lacks the full set of paired seeds."""


@dataclass(frozen=True, order=True)
class Condition:
    """A single model, occupancy, resolution and observable."""

    model: str
    occupancy_pct: int
    resolution: float
    input: str
    metric: str

    def fields(self) -> Row:
        """Return the identifying fields for export."""
        return dict(
            model=self.model,
            occupancy_pct=self.occupancy_pct,
            resolution=self.resolution,
            input=self.input,
            metric=self.metric,
        )


Groups: TypeAlias = dict[Condition, Values]


def load_groups(source: Path) -> Groups:
    """Read one value per seed for each reported metric, excluding the noiseless reference.

    Parameters
    ----------
    source
        Per-run CSV produced by the scoring module.

    Returns
    -------
    dict
        Each array is in the original seed order.

    Raises
    ------
    IncompleteComparisonError
        If a condition contains a repeated seed, missing seeds or invalid errors.
    """
    entries: dict[Condition, dict[int, float]] = defaultdict(dict)
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if seed < 0:
                continue
            for key in METRICS:
                if row[key] == "":
                    continue
                condition = Condition(
                    row["model"],
                    int(row["occupancy_pct"]),
                    float(row["resolution"]),
                    row["input"],
                    key,
                )
                error = float(row[key])
                if seed in entries[condition] or not np.isfinite(error) or error < 0:
                    msg = f"Invalid entry for {condition}, seed {seed}, error {error}"
                    raise IncompleteComparisonError(msg)
                entries[condition][seed] = error
    groups: Groups = {}
    for condition, errors in sorted(entries.items()):
        if tuple(sorted(errors)) != SEEDS:
            msg = f"Unexpected seed set for {condition} ({sorted(errors)})"
            raise IncompleteComparisonError(msg)
        groups[condition] = np.asarray([errors[seed] for seed in SEEDS], dtype=float)
    return groups


def _statistics(values: Values) -> Row:
    q1, median, q3 = np.quantile(values, QUANTILES)
    return dict(
        n=len(values),
        q25_pct=float(q1),
        median_pct=float(median),
        q75_pct=float(q3),
        at_most_10_pct=int(np.count_nonzero(values <= LIMIT)),
    )


def _contrasts(groups: Groups) -> list[Row]:
    results: list[Row] = []

    def add(label: str, key: Condition, reference: Condition) -> None:
        if reference not in groups:
            msg = f"Missing {reference} for {key}"
            raise IncompleteComparisonError(msg)
        new, old = groups[key], groups[reference]
        difference = new - old
        results.append(
            dict(
                contrast=label,
                **key.fields(),
                n=len(difference),
                reference_median_pct=float(np.median(old)),
                median_pct=float(np.median(new)),
                median_paired_change_pp=float(np.median(difference)),
                lower=int(np.count_nonzero(difference < 0)),
                higher=int(np.count_nonzero(difference > 0)),
            )
        )

    for key in groups:
        model, occupancy, limit, name, metric = (
            key.model,
            key.occupancy_pct,
            key.resolution,
            key.input,
            key.metric,
        )
        if model != ORIGINAL and name != "invsigma":
            add("model minus original", key, Condition(ORIGINAL, occupancy, limit, name, metric))
        if name == "invsigma" and metric == "step_error_pct":
            add(
                "inverse sigma map minus q map",
                key,
                Condition(model, MAIN, limit, name, "weighting_q_error_pct"),
            )
        if name == "qfofo" and metric != "weighting_q_error_pct":
            if limit == HIGH:
                add(
                    "1.0 minus 1.5 angstrom",
                    key,
                    Condition(model, occupancy, COMPARISON, name, metric),
                )
            add(
                "q map minus reciprocal dF/sigma",
                key,
                Condition(model, occupancy, limit, "dF_sigma", metric),
            )
    return results


def _write(name: str, rows: list[Row]) -> None:
    with (ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _explorer(groups: Groups) -> str:
    records: list[dict[str, object]] = []
    for key, values in groups.items():
        # The published inverse-sigma test retained only the matched step scores.
        if key.input == "invsigma" and key.metric not in (
            "step_error_pct",
            "weighting_q_error_pct",
        ):
            continue
        q1, median, q3 = np.quantile(values, QUANTILES)
        records.append(
            {
                **key.fields(),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "values": values.tolist(),
            }
        )
    template = (ROOT / "explore.template.html").read_text(encoding="utf-8")
    payload = json.dumps(records, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__DATA__", payload)


if __name__ == "__main__":
    data = load_groups(ROOT / "scores.csv")
    summaries = [{**key.fields(), **_statistics(values)} for key, values in data.items()]
    contrasts = _contrasts(data)
    _write("medians.csv", summaries)
    _write("paired.csv", contrasts)
    (ROOT / "comparison.html").write_text(_explorer(data), encoding="utf-8")
