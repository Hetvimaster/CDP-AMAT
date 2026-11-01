"""
shared/schemas.py

Contract 1 (B <-> C): registry schema.
Any change must be announced and logged in CHANGELOG.md.

Key facts about the data this encodes:
  - authority_id for dataset judgments = the metadata `path` (e.g. 2018_8_1_1076).
    It is unique after dedupe. `nc_display` (INSC id) is NOT unique -> alias only.
  - bench size is NOT in the metadata; it is parsed from the judgment text
    (Tier 2 only). Everywhere else it is UNKNOWN (None), never guessed.
  - status stays `unknown` until treatment extraction (L3) has run.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class CourtLevel(str, Enum):
    SUPREME_COURT = "supreme_court"
    HIGH_COURT = "high_court"
    TRIBUNAL = "tribunal"
    OTHER = "other"


# PROPOSAL - to be agreed with C / Prof. Mehta (rule 6 compares these).
COURT_RANK: dict[CourtLevel, int] = {
    CourtLevel.SUPREME_COURT: 3,
    CourtLevel.HIGH_COURT: 2,
    CourtLevel.TRIBUNAL: 1,
    CourtLevel.OTHER: 1,
}


class AuthorityStatus(str, Enum):
    UNKNOWN = "unknown"            # treatment extraction not run / no evidence
    ACTIVE = "active"              # extraction ran and found no adverse treatment
    OVERRULED = "overruled"
    DOUBTED = "doubted"
    PER_INCURIAM = "per_incuriam"
    REFERRED_TO_LARGER_BENCH = "referred_to_larger_bench"


BenchSource = Literal["pdf_header_scr", "manual", "none"]


class Authority(BaseModel):
    authority_id: str
    title: str
    nc_display: Optional[str] = None
    citation_forms: list[str] = Field(default_factory=list)

    court: CourtLevel
    court_name: Optional[str] = None
    court_rank: int

    decision_date: Optional[date] = None
    year: Optional[int] = None

    judges: list[str] = Field(default_factory=list)
    bench_size: Optional[int] = Field(default=None, ge=1)
    bench_size_known: bool = False
    bench_size_source: BenchSource = "none"
    is_constitution_bench: Optional[bool] = None   # None when bench unknown

    status: AuthorityStatus = AuthorityStatus.UNKNOWN
    status_set_by: Optional[str] = None            # authority_id of the case that set it

    statutes: list[str] = Field(default_factory=list)
    in_tier2: bool = False                         # full text + embeddings exist
    is_stub: bool = False                          # created from a citation, not from the dataset

    @model_validator(mode="after")
    def _consistency(self) -> "Authority":
        if self.decision_date is not None:
            if self.year is not None and self.year != self.decision_date.year:
                raise ValueError("year must equal decision_date.year")
            self.year = self.decision_date.year
        if self.court_rank != COURT_RANK[self.court]:
            raise ValueError(f"court_rank {self.court_rank} does not match court {self.court}")
        if self.bench_size_known:
            if self.bench_size is None or self.bench_size_source == "none":
                raise ValueError("bench_size_known requires bench_size and a source")
            self.is_constitution_bench = self.bench_size >= 5
        else:
            if self.bench_size is not None:
                raise ValueError("bench_size must be None when bench_size_known is False")
            self.is_constitution_bench = None
        return self


REGISTRY_DDL = """
CREATE TABLE IF NOT EXISTS authority_registry (
    authority_id          VARCHAR PRIMARY KEY,
    title                 VARCHAR,
    nc_display            VARCHAR,
    citation_forms        VARCHAR[],
    court                 VARCHAR,
    court_name            VARCHAR,
    court_rank            INTEGER,
    decision_date         DATE,
    year                  INTEGER,
    judges                VARCHAR[],
    bench_size            INTEGER,
    bench_size_known      BOOLEAN,
    bench_size_source     VARCHAR,
    is_constitution_bench BOOLEAN,
    status                VARCHAR,
    status_set_by         VARCHAR,
    statutes              VARCHAR[],
    in_tier2              BOOLEAN,
    is_stub               BOOLEAN
);
"""