"""
indexing/build_embeddings.py

Dense paragraph embeddings for the same paragraphs as the BM25 index (bm25_doc). Row i = doc_id i.
  python indexing/build_embeddings.py --selftest
  python indexing/build_embeddings.py                         encode all paragraphs -> data/index/para_emb.npy (+ meta json)
  python indexing/build_embeddings.py --query "per incuriam" [--as-of 2018] [--k 10]     read-only search

Needs bm25_doc (run indexing/build_bm25.py first). If bm25_doc is rebuilt, rebuild the embeddings too:
the meta file stores a fingerprint and --query refuses stale embeddings.
Does NOT write to the database and does NOT change authority_registry.status.
"""
import argparse
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/registry.duckdb"
OUT_DIR = Path("data/index")
EMB_PATH, META_PATH = OUT_DIR / "para_emb.npy", OUT_DIR / "para_emb_meta.json"
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "     # bge: for queries only, not for paragraphs
MAX_TOKENS = 256


def fingerprint(con) -> str:
    rows = con.cursor().execute("SELECT authority_id, para_no FROM bm25_doc ORDER BY doc_id").fetchall()
    return hashlib.md5("|".join(f"{a}:{p}" for a, p in rows).encode()).hexdigest()


def load_texts(con) -> list[str]:
    return con.cursor().execute("SELECT text FROM bm25_doc ORDER BY doc_id").fetchdf()["text"].tolist()


def load_years(con) -> np.ndarray:
    return con.cursor().execute("SELECT year FROM bm25_doc ORDER BY doc_id").fetchdf()["year"].to_numpy()


def get_encoder(name: str = MODEL):
    from sentence_transformers import SentenceTransformer          # imported here so --selftest needs no model
    m = SentenceTransformer(name)
    m.max_seq_length = MAX_TOKENS
    return m


def embed_all(con, encoder) -> np.ndarray:
    emb = encoder.encode(load_texts(con), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(emb, dtype=np.float32)


def dense_search(con, emb: np.ndarray, years: np.ndarray, encoder, query: str, k: int = 10,
                 as_of_year: int | None = None, query_prefix: str = QUERY_PREFIX) -> pd.DataFrame:
    """Top-k paragraphs by cosine similarity (embeddings are normalised). Same columns as build_bm25.search()."""
    cols = ["authority_id", "para_no", "year", "score", "text"]
    if not query.strip():
        return pd.DataFrame(columns=cols)
    q = np.asarray(encoder.encode([query_prefix + query], normalize_embeddings=True, show_progress_bar=False),
                   dtype=np.float32)[0]
    scores = emb @ q
    if as_of_year is not None:
        scores = np.where(years <= as_of_year, scores, -np.inf)
    top = np.argsort(-scores)[:k]
    top = top[np.isfinite(scores[top])]
    if len(top) == 0:
        return pd.DataFrame(columns=cols)
    cur = con.cursor()
    cur.register("ids", pd.DataFrame({"doc_id": top.astype(np.int64)}))
    rows = cur.execute("""SELECT d.doc_id, d.authority_id, d.para_no, d.year, d.text
                          FROM ids JOIN bm25_doc d USING (doc_id)""").fetchdf().set_index("doc_id")
    cur.close()
    out = rows.loc[top].reset_index(drop=True)
    out["score"] = scores[top]
    return out[cols]


class FakeEncoder:
    """Hashing bag-of-words, only for the self-test: no model download."""
    dim = 64

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def selftest() -> int:
    from indexing.build_bm25 import build_tables
    docs = [
        {"authority_id": "A", "para_no": 1, "year": 2018,
         "text": "The decision was held per incuriam and the matter was referred to a larger bench for reconsideration."},
        {"authority_id": "B", "para_no": 1, "year": 2019,
         "text": "The appeal concerning land acquisition compensation under the Land Acquisition Act is dismissed with costs."},
        {"authority_id": "C", "para_no": 4, "year": 2020,
         "text": "Per incuriam decisions given in ignorance of a binding precedent do not bind later benches."},
    ]
    con = duckdb.connect(":memory:")
    build_tables(con, docs)
    enc = FakeEncoder()
    emb, years = embed_all(con, enc), load_years(con)
    r1 = dense_search(con, emb, years, enc, "per incuriam larger bench", query_prefix="")
    r2 = dense_search(con, emb, years, enc, "per incuriam larger bench", as_of_year=2018, query_prefix="")
    r3 = dense_search(con, emb, years, enc, "land acquisition compensation", k=1, query_prefix="")
    fp1 = fingerprint(con)
    build_tables(con, docs[:2])
    checks = [
        ("one row per indexed paragraph", emb.shape == (3, FakeEncoder.dim)),
        ("rows are unit length", bool(np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5))),
        ("closest paragraph ranks first", list(r1.authority_id)[:1] == ["A"]),
        ("as-of filter drops later judgments", set(r2.authority_id) == {"A"}),
        ("k is respected and the right paragraph is found", list(r3.authority_id) == ["B"]),
        ("empty query returns nothing", dense_search(con, emb, years, enc, "  ", query_prefix="").empty),
        ("fingerprint changes when bm25_doc changes", fingerprint(con) != fp1),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--as-of", type=int, default=None)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    con = duckdb.connect(DB_PATH, read_only=True)
    if a.query:
        if not EMB_PATH.exists():
            sys.exit(f"{EMB_PATH} not found: run without --query to build it")
        meta = json.loads(META_PATH.read_text())
        if meta["fingerprint"] != fingerprint(con):
            sys.exit("bm25_doc changed since the embeddings were built: rebuild them (run without --query)")
        res = dense_search(con, np.load(EMB_PATH), load_years(con), get_encoder(meta["model"]), a.query, a.k, a.as_of)
        for r in res.itertuples():
            print(f"{r.score:6.3f}  {r.authority_id}  para {r.para_no}  ({r.year})  {' '.join(r.text.split())[:140]}")
        return

    n = con.cursor().execute("SELECT COUNT(*) FROM bm25_doc").fetchall()[0][0]
    print(f"encoding {n:,} paragraphs with {MODEL} (max {MAX_TOKENS} tokens each); this takes a while on CPU")
    emb = embed_all(con, get_encoder())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, emb)
    META_PATH.write_text(json.dumps({"model": MODEL, "n_docs": int(emb.shape[0]), "dim": int(emb.shape[1]),
                                     "fingerprint": fingerprint(con)}))
    print(f"wrote {EMB_PATH} {emb.shape} ({emb.nbytes / 1e6:.0f} MB) and {META_PATH}")


if __name__ == "__main__":
    main()