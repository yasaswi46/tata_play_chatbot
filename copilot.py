import json
import os
import sqlite3
from typing import Literal

import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
import pandas as pd
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_feature_table
from llm_client import call_llm
from part_d import POL_DIR, build_policy_collection, lc_messages_to_dicts, retrieve_from_col

DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")
OUT_BRIEFS = os.path.join("outputs", "retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band_from_prob(prob: float) -> str:
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    model,
    segments_df: pd.DataFrame,
    priority_df: pd.DataFrame,
    policy_col,
    valid_policy_files: set[str],
) -> dict:
    """Assemble subscriber facts, verify churn probability, retrieve policy context, and validate LLM brief."""
    sub_row = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    rech_rows = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )

    # Replace Python None from SQLite with np.nan before running feature builder & model pipeline
    sub_row = sub_row.replace({None: np.nan})
    feat_df = build_feature_table(sub_row, rech_rows)

    rescore_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    stored_prob = float(
        priority_df.loc[priority_df["subscriber_id"] == subscriber_id, "churn_probability"].values[0]
    )
    assert round(rescore_prob, 4) == round(stored_prob, 4), (
        f"Probability mismatch for {subscriber_id}: {rescore_prob:.6f} vs {stored_prob:.6f}"
    )

    r_band = risk_band_from_prob(stored_prob)
    tenure_int = int(feat_df["tenure_months"].values[0])
    n_failed_int = int(feat_df["n_failed_6m"].values[0])
    segment_name = str(
        segments_df.loc[segments_df["subscriber_id"] == subscriber_id, "segment_name"].values[0]
    )

    query = (
        f"retention offer for a {r_band} risk subscriber with "
        f"{tenure_int} months tenure and {n_failed_int} failed recharges"
    )
    hits = retrieve_from_col(policy_col, query, k=3)
    ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n{format_instructions}",
        ),
        (
            "human",
            "FACTS:\n"
            "subscriber_id: {subscriber_id}\n"
            "risk_band: {risk_band}\n"
            "tenure_months: {tenure_months}\n"
            "failed_recharges_6m: {failed_recharges_6m}\n"
            "segment: {segment}\n\n"
            "POLICY CONTEXT:\n{policy_context}",
        ),
    ]).partial(format_instructions=parser.get_format_instructions())

    msgs = lc_messages_to_dicts(
        prompt.invoke({
            "subscriber_id": subscriber_id,
            "risk_band": r_band,
            "tenure_months": tenure_int,
            "failed_recharges_6m": n_failed_int,
            "segment": segment_name,
            "policy_context": ctx_block,
        })
    )

    brief_obj = None
    for _ in range(3):
        raw_reply = call_llm(msgs)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"Expected subscriber_id {subscriber_id}, got {candidate.subscriber_id}")
            if candidate.risk_band != r_band:
                raise ValueError(f"Expected risk_band {r_band}, got {candidate.risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValueError) as e:
            msgs.append({"role": "assistant", "content": raw_reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {e}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to generate valid RetentionBrief for {subscriber_id}")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(stored_prob, 6),
            "risk_band": r_band,
            "tenure_months": tenure_int,
            "failed_recharges_6m": n_failed_int,
            "segment": segment_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main() -> None:
    mock_llm.reset()
    model = joblib.load(MODEL_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)
    priority_df = pd.read_csv(PRIORITY_PATH)
    policy_col, _ = build_policy_collection(size=400, overlap=60, name_suffix="copilot")
    valid_files = set(os.listdir(POL_DIR))

    records = []
    with sqlite3.connect(DB_PATH) as conn, open(OUT_BRIEFS, "w", encoding="utf-8") as fout:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(sid, conn, model, segments_df, priority_df, policy_col, valid_files)
            records.append(item)
            fout.write(json.dumps(item) + "\n")

    print(f"=== TASK 5: RETENTION COPILOT BRIEFS ({len(records)} VALID) ===")
    bands = pd.Series([r["brief"]["risk_band"] for r in records]).value_counts().to_dict()
    actions = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts().to_dict()
    sources = pd.Series([r["brief"]["policy_source"] for r in records]).value_counts().to_dict()

    print("Risk band counts:", bands)
    print("Recommended action counts:")
    for act, cnt in actions.items():
        print(f"  {cnt}x -> {act}")
    print("Policy sources:", sources)


if __name__ == "__main__":
    main()