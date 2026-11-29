"""Deterministic event features derived from the filing stream (the "filing_events" group).

The text_counts block measures *how much* a filing says about risk; this block
measures *what changed* between consecutive filings. A going-concern count of three
means little on its own — some filers carry boilerplate risk language every quarter —
but the same count appearing for the first time, or rising against the previous
filing, is the event a human analyst flags. Each column is therefore either an
indicator of a disclosure state or a change against the immediately prior filing of
the same ticker.

**Point-in-time contract.** The panel's decision grid is one row per ``(ticker,
filed)``, and these features are computed per filing and joined on that exact key —
not via an as-of scan. A row therefore can only ever see its own filing and the ones
before it; nothing about this computation can reach forward in time by construction.
The join must still be checked: a ticker/date mismatch would silently NaN a row, so
the builder asserts full coverage after the merge.

**NaN conventions.** "No prior filing" and "no usable text" are different facts from
"the value is zero", and each keeps its own NaN: deltas and the filing gap are NaN
for a ticker's first filing, and the material-weakness flag is NaN when the filing
contributed no text at all. The panel schema does not depend on data availability.

**Why "filing_events" and not "event_*" columns.** ``event_`` is a reserved prefix
(label event dates), so the group name is the reserved-free phrase and every column
uses a plain feature name.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from shingan.data.schema import FILING_EVENT_COLUMNS
from shingan.features.text import count_phrases, document_features
from shingan.logging_utils import get_logger

logger = get_logger(__name__)

#: Phrase whose presence in a filing marks the internal-control disclosure state.
#: Counted on whitespace-normalised text so a line break inside the phrase cannot
#: hide it.
MATERIAL_WEAKNESS_PHRASES: tuple[str, ...] = ("material weakness",)

#: The doc types this module accepts. The archive holds 10-K/10-Q sections only;
#: anything else would be new data and the explicit filter keeps a silent mix from
#: looking like coverage.
SUPPORTED_DOC_TYPES: tuple[str, ...] = ("10-K", "10-Q")


def _filing_texts(filings: pd.DataFrame) -> pd.DataFrame:
    """One row per ``(ticker, filed)`` with the sections joined and featurised.

    Sections of one filing date are joined with a blank line — the same separator
    contract as the prompt context builder, because ``segment_items`` re-splits on
    ``Item`` headings anchored to line starts.
    """
    grouped = (
        filings.assign(_text=filings["text"].astype(str))
        .groupby(["ticker", "filed"], sort=True)["_text"]
        .agg("\n\n".join)
        .reset_index()
    )
    grouped["filed"] = pd.to_datetime(grouped["filed"])
    features = grouped["_text"].map(lambda text: document_features(text))
    for column in ("going_concern_hits", "restatement_hits", "litigious_density"):
        grouped[column] = features.map(lambda record: record[column])
    grouped["material_weakness_hits"] = grouped["_text"].map(
        lambda text: float(count_phrases(text, MATERIAL_WEAKNESS_PHRASES))
    )
    return grouped


def compute_filing_event_features(filings: pd.DataFrame) -> pd.DataFrame:
    """Compute the ``filing_events`` feature block from the raw filing sections.

    Args:
        filings: Frame with ``ticker``, ``filed``, ``doc_type`` and ``text``. Other
            doc types than :data:`SUPPORTED_DOC_TYPES` are excluded rather than
            featurised, so an unexpected form cannot dilute the flags.

    Returns:
        A frame indexed like ``grid`` — one row per ``(ticker, filed)`` — holding
        exactly :data:`FILING_EVENT_COLUMNS`. Rows are sorted by ``(ticker, filed)``;
        the caller joins on the grid keys and must assert full coverage.
    """
    frame = filings.copy()
    frame["doc_type"] = frame["doc_type"].astype(str)
    supported = frame.loc[frame["doc_type"].isin(SUPPORTED_DOC_TYPES)]
    if supported.empty:
        return _empty_features(frame.index)

    texts = _filing_texts(supported)
    texts = texts.sort_values(["ticker", "filed"]).reset_index(drop=True)

    # Prior-filing values within the same ticker, shifted once. The groupby-shift is
    # what makes every delta strictly backward-looking.
    grouped = texts.groupby("ticker", sort=False)
    for column in ("going_concern_hits", "restatement_hits", "litigious_density"):
        texts[f"prior_{column}"] = grouped[column].shift(1)
    texts["prior_filed"] = grouped["filed"].shift(1)
    texts["prior_weakness_hits"] = grouped["material_weakness_hits"].shift(1)

    has_prior = texts["prior_filed"].notna()
    has_text = texts["going_concern_hits"].notna()

    weakness = texts["material_weakness_hits"].fillna(0.0)
    prior_weakness = texts["prior_weakness_hits"].fillna(0.0)

    out = pd.DataFrame(index=texts.index)
    out["ticker"] = texts["ticker"]
    out["as_of"] = texts["filed"]
    # A first filing has no prior state, so "new" is undefined rather than true —
    # every first filing would otherwise read as a fresh disclosure event.
    out["material_weakness_flag"] = np.where(has_text, (weakness > 0).astype(float), np.nan)
    out["material_weakness_new"] = np.where(
        has_prior & has_text,
        ((weakness > 0) & ~(prior_weakness > 0)).astype(float),
        np.nan,
    )
    out["going_concern_delta"] = np.where(
        has_prior & has_text,
        texts["going_concern_hits"] - texts["prior_going_concern_hits"],
        np.nan,
    )
    out["restatement_delta"] = np.where(
        has_prior & has_text,
        texts["restatement_hits"] - texts["prior_restatement_hits"],
        np.nan,
    )
    out["litigious_density_chg"] = np.where(
        has_prior & has_text,
        texts["litigious_density"] - texts["prior_litigious_density"],
        np.nan,
    )
    gap = (texts["filed"] - texts["prior_filed"]).dt.total_seconds() / 86400.0
    out["filing_gap_days"] = np.where(has_prior, gap, np.nan)

    columns = cast(list[str], list(FILING_EVENT_COLUMNS))
    return out[["ticker", "as_of", *columns]]


def _empty_features(index: pd.Index) -> pd.DataFrame:
    """An all-NaN frame with the right columns, for an empty or unsupported input."""
    del index  # the caller joins on keys; an empty table matches nothing by definition
    return pd.DataFrame(columns=["ticker", "as_of", *FILING_EVENT_COLUMNS])


__all__ = [
    "MATERIAL_WEAKNESS_PHRASES",
    "SUPPORTED_DOC_TYPES",
    "compute_filing_event_features",
]
