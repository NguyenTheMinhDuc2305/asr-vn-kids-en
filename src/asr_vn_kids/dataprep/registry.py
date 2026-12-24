from __future__ import annotations

import hashlib
import logging
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_SPLIT_SALT = "edupia_asr_v1"


def hash_speaker(raw_speaker_id: str, salt: str = DEFAULT_SPLIT_SALT) -> str:
    """One-way anonymized speaker hash so no raw student PII is stored or uploaded."""
    digest = hashlib.sha256(f"{salt}:{raw_speaker_id.strip()}".encode("utf-8")).hexdigest()
    return digest[:16]


def deterministic_split(raw_speaker_id: str, salt: str = DEFAULT_SPLIT_SALT) -> str:
    """Invariant speaker-disjoint split across all incremental data batches.

    Buckets (mod 100):
      - 0..1  -> test  (2% speakers)
      - 2..3  -> valid (2% speakers)
      - 4..99 -> train (96% speakers)
    """
    bucket = int(hashlib.sha256(f"{salt}:{raw_speaker_id.strip()}".encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 2:
        return "test"
    if bucket < 4:
        return "valid"
    return "train"


class DataRegistry:
    """SQLite registry tracking processed MongoDB doc_ids, clean VAD segments, and Shar batches."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=30000;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    speaker_hash TEXT NOT NULL,
                    split TEXT NOT NULL,
                    grade TEXT,
                    topic_name TEXT,
                    pronunciation_score REAL,
                    media_url TEXT NOT NULL,
                    raw_duration_sec REAL,
                    batch_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_detail TEXT,
                    mean_db REAL,
                    peak_db REAL,
                    clip_ratio REAL,
                    kept_speech_sec REAL DEFAULT 0.0,
                    num_segments INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_batch ON documents(batch_id);
                CREATE INDEX IF NOT EXISTS idx_documents_speaker_batch ON documents(speaker_hash, batch_id);
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

                CREATE TABLE IF NOT EXISTS segments (
                    segment_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    speaker_hash TEXT NOT NULL,
                    split TEXT NOT NULL,
                    grade TEXT,
                    topic_name TEXT,
                    pronunciation_score REAL,
                    batch_id TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    audio_relpath TEXT NOT NULL,
                    mean_db REAL,
                    peak_db REAL,
                    snr_db REAL,
                    speech_ratio REAL,
                    teacher1_text TEXT,
                    teacher2_text TEXT,
                    teacher_wer REAL,
                    final_text TEXT,
                    label_source TEXT,
                    status TEXT NOT NULL DEFAULT 'clean_unlabeled',
                    shard_idx INTEGER,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                );

                CREATE INDEX IF NOT EXISTS idx_segments_batch_split ON segments(batch_id, split);
                CREATE INDEX IF NOT EXISTS idx_segments_status ON segments(status);

                CREATE TABLE IF NOT EXISTS batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    shard_start_idx INTEGER NOT NULL,
                    shard_end_idx INTEGER NOT NULL,
                    num_segments INTEGER NOT NULL,
                    total_hours REAL NOT NULL,
                    hf_repo TEXT,
                    hf_tag TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def seen_doc_ids(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT doc_id FROM documents").fetchall()
            return {r["doc_id"] for r in rows}

    def speaker_counts_in_batch(self, batch_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT speaker_hash, COUNT(*) AS cnt FROM documents WHERE batch_id = ? GROUP BY speaker_hash",
                (batch_id,),
            ).fetchall()
            return {r["speaker_hash"]: int(r["cnt"]) for r in rows}

    def total_clean_seconds(self, batch_id: Optional[str] = None) -> float:
        with self._lock:
            if batch_id:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(duration_sec), 0.0) AS total FROM segments WHERE batch_id = ? AND status IN ('clean_unlabeled', 'labeled_ok', 'packaged')",
                    (batch_id,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(duration_sec), 0.0) AS total FROM segments WHERE status IN ('clean_unlabeled', 'labeled_ok', 'packaged')"
                ).fetchone()
            return float(row["total"])

    def upsert_document(self, record: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, collection, speaker_hash, split, grade, topic_name,
                    pronunciation_score, media_url, raw_duration_sec, batch_id,
                    status, error_detail, mean_db, peak_db, clip_ratio,
                    kept_speech_sec, num_segments, updated_at
                ) VALUES (
                    :doc_id, :collection, :speaker_hash, :split, :grade, :topic_name,
                    :pronunciation_score, :media_url, :raw_duration_sec, :batch_id,
                    :status, :error_detail, :mean_db, :peak_db, :clip_ratio,
                    :kept_speech_sec, :num_segments, :updated_at
                )
                ON CONFLICT(doc_id) DO UPDATE SET
                    status=excluded.status,
                    error_detail=excluded.error_detail,
                    mean_db=excluded.mean_db,
                    peak_db=excluded.peak_db,
                    clip_ratio=excluded.clip_ratio,
                    kept_speech_sec=excluded.kept_speech_sec,
                    num_segments=excluded.num_segments,
                    updated_at=excluded.updated_at
                """,
                {
                    "doc_id": record["doc_id"],
                    "collection": record["collection"],
                    "speaker_hash": record["speaker_hash"],
                    "split": record["split"],
                    "grade": record.get("grade"),
                    "topic_name": record.get("topic_name"),
                    "pronunciation_score": record.get("pronunciation_score"),
                    "media_url": record["media_url"],
                    "raw_duration_sec": record.get("raw_duration_sec"),
                    "batch_id": record["batch_id"],
                    "status": record["status"],
                    "error_detail": record.get("error_detail"),
                    "mean_db": record.get("mean_db"),
                    "peak_db": record.get("peak_db"),
                    "clip_ratio": record.get("clip_ratio"),
                    "kept_speech_sec": record.get("kept_speech_sec", 0.0),
                    "num_segments": record.get("num_segments", 0),
                    "updated_at": now,
                },
            )

    def insert_segments(self, segments: list[dict[str, Any]]) -> None:
        if not segments:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO segments (
                    segment_id, doc_id, collection, speaker_hash, split, grade,
                    topic_name, pronunciation_score, batch_id, start_sec, end_sec,
                    duration_sec, audio_relpath, mean_db, peak_db, snr_db,
                    speech_ratio, status, updated_at
                ) VALUES (
                    :segment_id, :doc_id, :collection, :speaker_hash, :split, :grade,
                    :topic_name, :pronunciation_score, :batch_id, :start_sec, :end_sec,
                    :duration_sec, :audio_relpath, :mean_db, :peak_db, :snr_db,
                    :speech_ratio, :status, :updated_at
                )
                """,
                [{**s, "status": s.get("status", "clean_unlabeled"), "updated_at": now} for s in segments],
            )

    def fetch_unpacked_segments(self, batch_id: str, split: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM segments
                WHERE batch_id = ? AND split = ? AND status = 'clean_unlabeled'
                ORDER BY segment_id ASC
                """,
                (batch_id, split),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_segments_packaged(self, segment_ids: list[str], shard_idx: int) -> None:
        if not segment_ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE segments SET status = 'packaged', shard_idx = ?, updated_at = ? WHERE segment_id = ?",
                [(shard_idx, now, sid) for sid in segment_ids],
            )

    def next_shard_index(self, split: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(shard_end_idx) AS max_idx FROM batches WHERE split = ?",
                (split,),
            ).fetchone()
            if row is None or row["max_idx"] is None:
                return 0
            return int(row["max_idx"]) + 1

    def record_batch_export(
        self,
        *,
        batch_id: str,
        split: str,
        shard_start_idx: int,
        shard_end_idx: int,
        num_segments: int,
        total_hours: float,
        hf_repo: Optional[str] = None,
        hf_tag: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO batches (
                    batch_id, split, shard_start_idx, shard_end_idx,
                    num_segments, total_hours, hf_repo, hf_tag, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (batch_id, split, shard_start_idx, shard_end_idx, num_segments, total_hours, hf_repo, hf_tag, now),
            )

    def summary_stats(self, batch_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            where_doc = "WHERE batch_id = ?" if batch_id else ""
            params = (batch_id,) if batch_id else ()

            doc_status = {
                r["status"]: r["cnt"]
                for r in self._conn.execute(
                    f"SELECT status, COUNT(*) AS cnt FROM documents {where_doc} GROUP BY status",
                    params,
                ).fetchall()
            }
            split_hours = {
                r["split"]: {
                    "segments": int(r["cnt"]),
                    "hours": round(float(r["sec"]) / 3600.0, 4),
                    "speakers": int(r["speakers"]),
                }
                for r in self._conn.execute(
                    f"""
                    SELECT split, COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0.0) AS sec,
                           COUNT(DISTINCT speaker_hash) AS speakers
                    FROM segments {where_doc}
                    GROUP BY split
                    """,
                    params,
                ).fetchall()
            }
            grade_hours = {
                (r["grade"] or "UNKNOWN"): {
                    "segments": int(r["cnt"]),
                    "hours": round(float(r["sec"]) / 3600.0, 4),
                }
                for r in self._conn.execute(
                    f"""
                    SELECT grade, COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0.0) AS sec
                    FROM segments {where_doc}
                    GROUP BY grade
                    """,
                    params,
                ).fetchall()
            }
            collection_hours = {
                r["collection"]: {
                    "segments": int(r["cnt"]),
                    "hours": round(float(r["sec"]) / 3600.0, 4),
                }
                for r in self._conn.execute(
                    f"""
                    SELECT collection, COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0.0) AS sec
                    FROM segments {where_doc}
                    GROUP BY collection
                    """,
                    params,
                ).fetchall()
            }
            total_sec = sum(v["hours"] * 3600.0 for v in split_hours.values())
            return {
                "batch_id": batch_id or "ALL",
                "documents_by_status": doc_status,
                "total_clean_hours": round(total_sec / 3600.0, 4),
                "by_split": split_hours,
                "by_grade": grade_hours,
                "by_collection": collection_hours,
            }

    def snapshot_copy(self, dest_path: Path) -> Path:
        """Create a consistent SQLite backup copy safe for uploading to MinIO or HF."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".sqlite.tmp")
        with self._lock:
            dst_conn = sqlite3.connect(str(tmp_path))
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()
        shutil.move(str(tmp_path), str(dest_path))
        return dest_path
