"""Rank a whole file of customers (the web version of 'predict.py rank')."""
import io

import pandas as pd

from . import config
from .model_service import ValidationError


def read_customer_file(raw_bytes):
    """Read an uploaded CSV. Accepts ; or , as separator."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationError("The file could not be read. Save it as a CSV (UTF-8) and try again.")
    for sep in (";", ","):
        try:
            frame = pd.read_csv(io.StringIO(text), sep=sep)
        except Exception:
            continue
        if frame.shape[1] > 1:
            frame.columns = [str(c).strip() for c in frame.columns]
            return frame
    raise ValidationError("The file is not a valid CSV with several columns.")


def rank_customers(frame, service):
    """Validate and score every customer. Returns a dict with rows and a summary."""
    if frame.empty:
        raise ValidationError("The file has no customer rows.")
    if len(frame) > config.MAX_RANK_ROWS:
        raise ValidationError(f"The file has {len(frame)} rows. The limit is {config.MAX_RANK_ROWS}.")

    missing = [f for f in service.features if f not in frame.columns]
    if missing:
        raise ValidationError("The file is missing required columns.",
                              [f"Missing column: {name}" for name in missing])

    data = frame[service.features].copy()
    problems = []
    for field in service.fields:
        name = field["name"]
        if field["kind"] == "choice":
            data[name] = data[name].astype(str).str.strip().str.lower()
            unknown = sorted(set(data[name]) - set(field["options"]))
            if unknown:
                problems.append(f"Column '{name}' has values the model does not know: "
                                f"{unknown[:5]}. Allowed: {', '.join(field['options'])}.")
        else:
            numbers = pd.to_numeric(data[name], errors="coerce")
            bad = numbers.isna() | (numbers != numbers.round())
            if bad.any():
                rows = (bad[bad].index[:5] + 2).tolist()       # +2: header line + 1-based
                problems.append(f"Column '{name}' must contain whole numbers (check file lines {rows}).")
                continue
            out_of_range = (numbers < field["min"]) | (numbers > field["max"])
            if out_of_range.any():
                rows = (out_of_range[out_of_range].index[:5] + 2).tolist()
                problems.append(f"Column '{name}' must be between {field['min']} and "
                                f"{field['max']} (check file lines {rows}).")
                continue
            data[name] = numbers.astype(int)
    if problems:
        raise ValidationError("The file has problems. Nothing was scored.", problems)

    scores, decisions = service.score_frame(service.encode_frame(data))
    result = data.copy()
    result["score"] = scores
    result["decision"] = decisions
    result.insert(0, "customer_no", range(1, len(result) + 1))
    result = result.sort_values("score", ascending=False, kind="stable")

    calls = int((result["decision"] == "CALL").sum())
    bins = pd.cut(result["score"], [-0.001, 0.2, 0.4, 0.6, 0.8, 1.0],
                  labels=["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"])
    return {
        "frame": result,
        "summary": {
            "total": int(len(result)),
            "call": calls,
            "skip": int(len(result) - calls),
            "call_share": round(calls / len(result), 3),
            "score_bands": {str(k): int(v) for k, v in bins.value_counts().sort_index().items()},
            "tied_scores_note": "Many customers share the same score because a decision tree "
                                "groups customers into a few types.",
        },
    }
