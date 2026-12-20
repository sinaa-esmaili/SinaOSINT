"""Berkeley Protocol SHA-256 chain-of-custody and responsible OSINT ethics helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest for a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CustodyRecord:
    """Single Berkeley Protocol chain-of-custody entry (hash-chained)."""

    artifact_path: str
    role: str
    sha256: str
    size_bytes: int
    recorded_utc: str
    note: str = ""
    prev_sha256: str = ""
    entry_sha256: str = ""

    def compute_entry_sha256(self) -> str:
        payload = {
            "artifact_path": self.artifact_path,
            "role": self.role,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "recorded_utc": self.recorded_utc,
            "note": self.note,
            "prev_sha256": self.prev_sha256,
        }
        return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CustodyLedger:
    """Append-only SHA-256 hash-chained custody ledger for input media and artifacts."""

    GENESIS_HASH = "0" * 64

    def __init__(self, case_id: str, created_utc: str | None = None) -> None:
        self.case_id = case_id
        self.created_utc = created_utc or utc_now_iso()
        self.records: list[CustodyRecord] = []

    def record_artifact(
        self,
        path: str | Path,
        role: str = "artifact",
        note: str = "",
    ) -> CustodyRecord:
        """Hash an existing file and append it to the hash-chained custody ledger."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Cannot record missing artifact: {p}")
        resolved = p.resolve()
        prev_hash = self.records[-1].entry_sha256 if self.records else self.GENESIS_HASH
        rec = CustodyRecord(
            artifact_path=str(resolved.as_posix()),
            role=role,
            sha256=sha256_file(resolved),
            size_bytes=resolved.stat().st_size,
            recorded_utc=utc_now_iso(),
            note=note,
            prev_sha256=prev_hash,
        )
        rec.entry_sha256 = rec.compute_entry_sha256()
        self.records.append(rec)
        return rec

    def verify_all(self) -> list[dict[str, Any]]:
        """Re-hash every recorded artifact and validate the SHA-256 chain links."""
        results: list[dict[str, Any]] = []
        expected_prev = self.GENESIS_HASH
        for rec in self.records:
            p = Path(rec.artifact_path)
            chain_ok = bool(
                isinstance(rec.prev_sha256, str)
                and len(rec.prev_sha256) == 64
                and isinstance(rec.entry_sha256, str)
                and len(rec.entry_sha256) == 64
                and rec.prev_sha256 == expected_prev
                and rec.entry_sha256 == rec.compute_entry_sha256()
            )
            expected_prev = rec.entry_sha256 if chain_ok else ""
            if not p.is_file():
                results.append(
                    {
                        "artifact_path": rec.artifact_path,
                        "role": rec.role,
                        "expected_sha256": rec.sha256,
                        "actual_sha256": None,
                        "chain_ok": chain_ok,
                        "ok": False,
                        "status": "MISSING",
                    }
                )
                continue
            actual = sha256_file(p)
            file_ok = actual == rec.sha256
            ok = file_ok and chain_ok
            if not file_ok:
                status = "TAMPERED"
            elif not chain_ok:
                status = "CHAIN_BROKEN"
            else:
                status = "OK"
            results.append(
                {
                    "artifact_path": rec.artifact_path,
                    "role": rec.role,
                    "expected_sha256": rec.sha256,
                    "actual_sha256": actual,
                    "chain_ok": chain_ok,
                    "ok": ok,
                    "status": status,
                }
            )
        return results

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": "Berkeley-Protocol-SHA256",
            "case_id": self.case_id,
            "created_utc": self.created_utc,
            "updated_utc": utc_now_iso(),
            "records": [r.to_dict() for r in self.records],
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CustodyLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ledger = cls(case_id=data["case_id"], created_utc=data.get("created_utc"))
        ledger.records = [CustodyRecord(**r) for r in data.get("records", [])]
        return ledger
