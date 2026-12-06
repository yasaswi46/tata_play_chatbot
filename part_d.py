import csv
import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_CLASS = os.path.join("outputs", "ticket_classification.csv")
OUT_EXTRACT = os.path.join("outputs", "ticket_extractions.jsonl")
OUT_RAG = os.path.join("outputs", "rag_eval.csv")

os.makedirs("outputs", exist_ok=True)


def lc_messages_to_dicts(prompt_value) -> list[dict]:
    """Convert LangChain PromptValue messages to OpenAI-compatible role/content dicts."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in prompt_value.to_messages()
    ]


# ---------------------------------------------------------
# Task 1: Client Demonstrations
# ---------------------------------------------------------
def run_task1_demos() -> None:
    print("=== TASK 1: CLIENT DEMONSTRATIONS ===")

    # (a) 401 and 404 errors
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], api_key="")
    except RuntimeError as e:
        print("(a1) Missing auth header raised:", e)

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], url="https://openrouter.ai/api/v1/wrong")
    except RuntimeError as e:
        print("(a2) Wrong URL raised:", e)

    # (b) finish_reason == "length"
    mock_llm.reset()
    out_short = call_llm([{"role": "user", "content": "Explain your capabilities."}], max_tokens=3)
    print("(b) max_tokens=3 output:", repr(out_short))

    # (c) Stateless memory check
    mock_llm.reset()
    ans_no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    ans_with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha!"},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Without history: {ans_no_mem!r} | With history: {ans_with_mem!r}")

    # (d) 30 simple calls triggering 3 rate limits -> 33 total post() calls
    mock_llm.reset()
    for _ in range(30):
        call_llm([{"role": "user", "content": "Ping"}])
    total_posts = mock_llm._state["calls"]
    print(f"(d) 30 calls completed -> total post() calls = {total_posts} (recovered {total_posts - 30} rate limits)")


# ---------------------------------------------------------
# Task 2: Prompt Design & Few-Shot Classification
# ---------------------------------------------------------
def run_task2_classification() -> None:
    print("\n=== TASK 2: TICKET CLASSIFICATION ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy().reset_index(drop=True)
    examples = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    valid_labels = {"billing", "signal", "plan_change", "cancellation"}

    def invoke_llm(prompt_val) -> str:
        return call_llm(lc_messages_to_dicts(prompt_val))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create new labels."
    )
    few_shot_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples.iterrows()
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{few_shot_block}"

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        prompt = ChatPromptTemplate.from_messages([
            ("system", "{sys}"),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | invoke_llm | StrOutputParser()
        preds = [chain.invoke({"sys": sys_prompt, "ticket_text": t}).strip() for t in readable["text"]]
        recovered = mock_llm._state["calls"] - len(readable)

        valid_cnt = sum(p in valid_labels for p in preds)
        correct_cnt = sum(p == y for p, y in zip(preds, readable["true_category"]))
        acc = correct_cnt / len(readable) * 100
        results[name] = preds
        print(
            f"{name:10s} -> valid={valid_cnt}/{len(readable)}, "
            f"correct={correct_cnt}/{len(readable)} ({acc:.2f}%), recovered_429={recovered}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(OUT_CLASS, index=False)

    wrong = readable[out_df["few_shot"] != out_df["true_category"]].copy()
    wrong["predicted"] = out_df.loc[wrong.index, "few_shot"]
    print("\nTickets misclassified by few-shot:")
    print(wrong[["ticket_id", "true_category", "predicted", "text"]].to_string(index=False))


# ---------------------------------------------------------
# Task 3: Validated Structured Extraction with Retry
# ---------------------------------------------------------
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task3_extraction() -> None:
    print("\n=== TASK 3: STRUCTURED EXTRACTION & PYDANTIC VALIDATION ===")

    # 3 hand-made validation demos
    r_coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Demo 1 (urgency='3') -> coerced urgency={r_coerced.urgency!r} (type={type(r_coerced.urgency).__name__})")

    for label, bad_kwargs in [
        ("Demo 2 (urgency=9)", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**bad_kwargs)
        except ValidationError as ve:
            err = ve.errors()[0]
            print(f"{label} -> field={err['loc']}, error_type={err['type']}")

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields as JSON.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    first_try_ok = 0
    retry_ok = 0
    manual_review = 0
    json_parse_fails = 0
    schema_fails = 0
    valid_records = []

    with open(OUT_EXTRACT, "w", encoding="utf-8") as fout:
        for _, row in tickets.iterrows():
            tid = row["ticket_id"]
            t_text = str(row["text"])
            msgs = lc_messages_to_dicts(prompt.invoke({"ticket_text": t_text}))

            status = "manual_review"
            rec_obj = None
            attempts_used = 0

            for attempt in range(1, 4):  # 1 initial + up to 2 retries
                attempts_used = attempt
                raw_reply = call_llm(msgs)
                try:
                    rec_obj = parser.parse(raw_reply)
                    status = "valid"
                    if attempt == 1:
                        first_try_ok += 1
                    else:
                        retry_ok += 1
                    valid_records.append(rec_obj)
                    break
                except OutputParserException as e:
                    if attempt == 1:
                        if "Invalid json output" in str(e):
                            json_parse_fails += 1
                        else:
                            schema_fails += 1
                    msgs.append({"role": "assistant", "content": raw_reply})
                    msgs.append({"role": "user", "content": f"VALIDATION ERROR: {e}"})

            if status == "manual_review":
                manual_review += 1

            line = {
                "ticket_id": tid,
                "status": status,
                "attempts": attempts_used,
                "record": json.loads(rec_obj.model_dump_json()) if rec_obj else None,
            }
            fout.write(json.dumps(line) + "\n")

    recovered_429 = mock_llm._state["calls"] - (first_try_ok + retry_ok * 2 + manual_review * 3)
    refund_true = sum(r.wants_refund for r in valid_records)
    null_sid = sum(r.subscriber_id is None for r in valid_records)

    print(f"First-attempt valid: {first_try_ok} | Valid after retry: {retry_ok} | Manual review: {manual_review}")
    print(f"First-attempt failures: {json_parse_fails + schema_fails} (JSON={json_parse_fails}, Schema={schema_fails})")
    print(f"Recovered 429 rate limits: {recovered_429}")
    print(f"Among {len(valid_records)} valid records -> wants_refund=True: {refund_true}, null subscriber_id: {null_sid}")


# ---------------------------------------------------------
# Task 4: Retrieval-Augmented Policy Assistant
# ---------------------------------------------------------
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping windows while ensuring every chunk adds new characters."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text) or (start == 0 and len(text) > 0):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(size: int = 400, overlap: int = 60, name_suffix: str = "400"):
    client = chromadb.Client()
    # Uses Chroma's built-in ONNXMiniLM_L6_V2 (no PyTorch dependency needed; swap to SentenceTransformerEmbeddingFunction if preferred)
    ef = embedding_functions.ONNXMiniLM_L6_V2()
    col_name = f"policies_{name_suffix}"
    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    col = client.create_collection(
        name=col_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids, docs, metas = [], [], []
    per_file_counts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        chunks = chunk_text(content, size=size, overlap=overlap)
        per_file_counts[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})

    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, per_file_counts


def retrieve_from_col(col, query: str, k: int = 3) -> list[dict]:
    res = col.query(query_texts=[query], n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta["source"],
            "similarity": 1.0 - float(dist),
            "text": doc,
        })
    return hits


def run_task4_rag() -> None:
    print("\n=== TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT ===")
    col_400, counts_400 = build_policy_collection(size=400, overlap=60, name_suffix="400")
    print(f"(a) Chunk counts (400/60): total={sum(counts_400.values())} -> {counts_400}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    answerable = eval_df[eval_df["expected_file"] != ""]
    unanswerable = eval_df[eval_df["expected_file"] == ""]

    # Keyword baseline
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            words = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP
        policy_texts[fname] = words

    kw_top1_hits = 0
    for _, row in answerable.iterrows():
        q_words = set(re.findall(r"[a-z]+", row["question"].lower())) - mock_llm.STOP
        best_file = min(
            policy_texts.keys(),
            key=lambda fn: (-len(q_words & policy_texts[fn]), fn),
        )
        if best_file == row["expected_file"]:
            kw_top1_hits += 1

    # Vector retrieval evaluation
    top3_hits = 0
    top1_hits = 0
    ans_sims = []
    unans_sims = []

    all_hits = []
    for _, row in eval_df.iterrows():
        hits = retrieve_from_col(col_400, row["question"], k=3)
        all_hits.append(hits)
        if row["expected_file"]:
            ans_sims.append(hits[0]["similarity"])
            if hits[0]["source"] == row["expected_file"]:
                top1_hits += 1
            if any(h["source"] == row["expected_file"] for h in hits):
                top3_hits += 1
        else:
            unans_sims.append(hits[0]["similarity"])

    print(f"(c) Vector retrieval -> top-3 hits: {top3_hits}/12 | top-1 hits: {top1_hits}/12")
    print(f"    Answerable top-1 sim range: {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean={sum(ans_sims)/len(ans_sims):.3f})")
    print(f"    Unanswerable top-1 sims   : {[round(s, 3) for s in unans_sims]}")
    print(f"    Keyword baseline top-1    : {kw_top1_hits}/12")

    threshold = 0.32
    mock_llm.reset()
    grounded_fact_hits = 0
    unans_fallback_hits = 0
    rag_rows = []

    for idx, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        exp_fact = row["expected_fact"]
        hits = all_hits[idx]

        # Grounded answer
        if hits[0]["similarity"] < threshold:
            g_ans = "I don't have enough information to answer that."
        else:
            ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
            user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{q}"
            g_ans = call_llm([
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer using only the context below. Say I don't have enough information to answer that. otherwise.",
                },
                {"role": "user", "content": user_msg},
            ])

        # Ungrounded answer
        u_ans = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": q},
        ])

        if exp_file:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans.strip() == "I don't have enough information to answer that.":
                unans_fallback_hits += 1

        rag_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": hits[0]["source"],
            "top1_similarity": round(hits[0]["similarity"], 4),
            "hit_at_3": any(h["source"] == exp_file for h in hits) if exp_file else "",
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(rag_rows).to_csv(OUT_RAG, index=False)
    print(f"(d) Grounded facts matched: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallback_hits}/4")

    # (e) Chunk size 200 / overlap 30 comparison
    col_200, counts_200 = build_policy_collection(size=200, overlap=30, name_suffix="200")
    mock_llm.reset()
    fact_in_top3 = 0
    grounded_200_hits = 0

    for _, row in answerable.iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"]
        hits = retrieve_from_col(col_200, q, k=3)
        if any(exp_fact.lower() in h["text"].lower() for h in hits):
            fact_in_top3 += 1

        if hits[0]["similarity"] < threshold:
            g_ans = "I don't have enough information to answer that."
        else:
            ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
            user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{q}"
            g_ans = call_llm([
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer using only the context below. Say I don't have enough information to answer that. otherwise.",
                },
                {"role": "user", "content": user_msg},
            ])
        if exp_fact.lower() in g_ans.lower():
            grounded_200_hits += 1

    print(
        f"(e) Smaller chunks (200/30): total_chunks={sum(counts_200.values())}, "
        f"fact_in_top3={fact_in_top3}/12, grounded_answers_with_fact={grounded_200_hits}/12"
    )


def main() -> None:
    run_task1_demos()
    run_task2_classification()
    run_task3_extraction()
    run_task4_rag()


if __name__ == "__main__":
    main()