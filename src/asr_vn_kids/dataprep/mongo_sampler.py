from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from asr_vn_kids.dataprep.registry import deterministic_split, hash_speaker

logger = logging.getLogger(__name__)


@dataclass
class CandidateDocument:
    doc_id: str
    collection: str
    speaker_hash: str
    split: str
    grade: str
    topic_name: str
    pronunciation_score: Optional[float]
    media_url: str
    raw_duration_sec: float


def resolve_mongodb_uri(explicit_uri: Optional[str] = None) -> str:
    """Resolve MongoDB URI from CLI flag, MONGODB_URI env, or local MCP config (without logging secrets)."""
    if explicit_uri:
        return explicit_uri
    if os.getenv("MONGODB_URI"):
        return os.environ["MONGODB_URI"]

    # Check local workspace MCP config if available
    search_roots = [Path.cwd(), Path.cwd().parent, Path(__file__).resolve().parents[4]]
    for root in search_roots:
        mcp_cfg = root / ".agents" / "plugins" / "mongodb" / "mcp_config.json"
        if mcp_cfg.exists():
            data = json.loads(mcp_cfg.read_text(encoding="utf-8"))
            servers = data.get("mcpServers", {})
            for name in ("Mongo-AI", "mongoDb", "mongodb"):
                uri = servers.get(name, {}).get("env", {}).get("MDB_MCP_CONNECTION_STRING")
                if uri:
                    return uri

    raise RuntimeError(
        "MongoDB connection string not found. Pass --mongo-uri or set MONGODB_URI."
    )


def _normalize_grade(raw_grade: Optional[str]) -> str:
    if not raw_grade:
        return "UNKNOWN"
    g = str(raw_grade).strip().upper()
    if g.isdigit():
        return f"GRADE_{g}"
    return g


def sample_edupia_candidates(
    mongo_uri: str,
    *,
    database: str = "edupia_ai",
    seen_doc_ids: set[str],
    speaker_counts: dict[str, int],
    max_docs_per_speaker_per_batch: Optional[int] = 2,
    min_pronunciation_score: float = 3.0,
    min_raw_duration: float = 10.0,
    max_raw_duration: float = 120.0,
    max_candidates: int = 5000,
    include_free_trial: bool = True,
    free_trial_ratio: float = 0.08,
) -> list[CandidateDocument]:
    """Stratified round-robin sampler across grades & pronunciation scores from MongoDB edupia_ai."""
    from pymongo import MongoClient

    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=15000)
    db = client[database]

    grades = [f"GRADE_{i}" for i in range(1, 10)]
    score_buckets = [(3, 4), (5, 6), (7, 8), (9, 10)]
    strata = [(g, lo, hi) for g in grades for (lo, hi) in score_buckets]

    free_trial_quota = int(max_candidates * free_trial_ratio) if include_free_trial else 0
    sse_quota = max_candidates - free_trial_quota

    sse_col = db["speaking_score_evaluation"]

    # Open lazy MongoDB cursors per (grade, score_bucket) so multi-wave 50h+ runs
    # seamlessly skip seen_doc_ids without ever hitting a small static .limit() ceiling.
    stratum_cursors = []
    for grade, lo, hi in strata:
        raw_num = grade.replace("GRADE_", "")
        query = {
            "status": "SUCCESS",
            "grade": {"$in": [grade, raw_num]},
            "evaluationMediaUrl": {"$regex": r"^https://(static-exam-speak|static)\.edupia\.vn/"},
            "evaluationResult.duration": {"$gte": min_raw_duration, "$lte": max_raw_duration},
            "evaluationResult.summaryResult.pronunciationScore": {"$gte": max(lo, min_pronunciation_score), "$lte": hi},
        }
        projection = {
            "_id": 1,
            "username": 1,
            "phone": 1,
            "grade": 1,
            "topicName": 1,
            "evaluationMediaUrl": 1,
            "evaluationResult.duration": 1,
            "evaluationResult.summaryResult.pronunciationScore": 1,
        }
        cursor = sse_col.find(query, projection).sort("_id", -1).batch_size(100)
        stratum_cursors.append(cursor)

    stratum_iters: list[Iterator[dict]] = [iter(c) for c in stratum_cursors]

    selected: list[CandidateDocument] = []
    local_seen = set(seen_doc_ids)
    local_spk = dict(speaker_counts)

    # Round-robin across all (grade, score_bucket) strata for balanced representation
    while len(selected) < sse_quota and stratum_iters:
        next_iters: list[Iterator[dict]] = []
        for it in stratum_iters:
            if len(selected) >= sse_quota:
                break
            pushed = False
            for doc in it:
                doc_id = str(doc["_id"])
                if doc_id in local_seen:
                    continue
                raw_spk = str(doc.get("username") or doc.get("phone") or doc_id)
                spk_hash = hash_speaker(raw_spk)
                if (
                    max_docs_per_speaker_per_batch is not None
                    and local_spk.get(spk_hash, 0) >= max_docs_per_speaker_per_batch
                ):
                    continue

                eval_res = doc.get("evaluationResult") or {}
                summary = eval_res.get("summaryResult") or {}
                selected.append(
                    CandidateDocument(
                        doc_id=doc_id,
                        collection="speaking_score_evaluation",
                        speaker_hash=spk_hash,
                        split=deterministic_split(raw_spk),
                        grade=_normalize_grade(doc.get("grade")),
                        topic_name=str(doc.get("topicName") or "")[:160],
                        pronunciation_score=float(summary["pronunciationScore"])
                        if summary.get("pronunciationScore") is not None
                        else None,
                        media_url=str(doc["evaluationMediaUrl"]).strip(),
                        raw_duration_sec=float(eval_res.get("duration") or 0.0),
                    )
                )
                local_seen.add(doc_id)
                local_spk[spk_hash] = local_spk.get(spk_hash, 0) + 1
                pushed = True
                break
            if pushed:
                next_iters.append(it)
        stratum_iters = next_iters

    # Optional small slice from free_trial_video_service (guardrailValid=True only)
    if free_trial_quota > 0:
        ft_col = db["free_trial_video_service"]
        ft_cursor = (
            ft_col.find(
                {
                    "guardrailValid": True,
                    "status": "SUCCESS",
                    "audioUrl": {"$regex": r"^https://static-mass\.edupia\.vn/"},
                },
                {"_id": 1, "profileId": 1, "audioUrl": 1, "correctText": 1},
            )
            .sort("_id", -1)
            .batch_size(100)
        )
        added_ft = 0
        for doc in ft_cursor:
            if added_ft >= free_trial_quota:
                break
            doc_id = str(doc["_id"])
            if doc_id in local_seen:
                continue
            raw_spk = f"ft_{doc.get('profileId') or doc_id}"
            spk_hash = hash_speaker(raw_spk)
            if (
                max_docs_per_speaker_per_batch is not None
                and local_spk.get(spk_hash, 0) >= max_docs_per_speaker_per_batch
            ):
                continue
            selected.append(
                CandidateDocument(
                    doc_id=doc_id,
                    collection="free_trial_video_service",
                    speaker_hash=spk_hash,
                    split=deterministic_split(raw_spk),
                    grade="FREE_TRIAL",
                    topic_name=str(doc.get("correctText") or "")[:160],
                    pronunciation_score=None,
                    media_url=str(doc["audioUrl"]).strip(),
                    raw_duration_sec=0.0,
                )
            )
            local_seen.add(doc_id)
            local_spk[spk_hash] = local_spk.get(spk_hash, 0) + 1
            added_ft += 1

    for cur in stratum_cursors:
        try:
            cur.close()
        except Exception:
            pass
    client.close()
    logger.info(
        "Sampled %d new candidate documents (speaking_score_evaluation=%d, free_trial_video_service=%d)",
        len(selected),
        sum(1 for d in selected if d.collection == "speaking_score_evaluation"),
        sum(1 for d in selected if d.collection == "free_trial_video_service"),
    )
    return selected
