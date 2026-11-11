"""
registry/fill_older_benches.py

Bench sizes for OLDER authorities that the citation graph points at (the Tier 2 slice already has them).
  python registry/fill_older_benches.py --selftest
  python registry/fill_older_benches.py                       plan only: which years / how many PDFs (nothing downloaded)
  python registry/fill_older_benches.py --fetch               download one year's tar at a time, parse page 1, save
                                                              data/interim/older_benches.csv (resumable), delete the tar
  python registry/fill_older_benches.py --write               apply the CSV to authority_registry (unknown benches only)
  options: --top N (most-cited authorities, default 300)   --max-years N (default 8)

Targets = authorities cited by Tier 2 judgments (table citation_edge) whose bench is unknown, most cited first.
Needed PDFs are saved to data/raw/year=Y/english/ so registry/bench_sampler.py can spot-check them later.
--write: only status 'ok'; rows without a 'JJ.' ending (no_tail) stay unknown; a known bench is never overwritten.
Does NOT change authority_registry.status.
"""
import argparse
import io
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd
import pymupdf

from registry.apply_bench import CONSTITUTION_MIN
from registry.bench_parser import parse_bench

DB_PATH = "data/registry.duckdb"
CSV = Path("data/interim/older_benches.csv")
RAW_ROOT = Path("data/raw")
TMP = Path("data/interim/_tar_tmp")
S3 = "s3://indian-supreme-court-judgments/data/tar/year={y}/english/english.tar"
COLS = ["authority_id", "year", "status", "bench_size", "judges", "flags", "raw", "cited_by"]


def plan(con, top: int, max_years: int, done: set) -> pd.DataFrame:
    """Most-cited authorities with an unknown bench, limited to the `max_years` years that hold the most citations."""
    df = con.execute("""
        SELECT r.authority_id, r.year, COUNT(DISTINCT e.source) AS cited_by
        FROM citation_edge e JOIN authority_registry r ON r.authority_id = e.target
        WHERE r.year IS NOT NULL AND NOT COALESCE(r.bench_size_known, FALSE)
        GROUP BY r.authority_id, r.year""").fetchdf()
    df = df[~df["authority_id"].isin(done)]
    df = df.sort_values(["cited_by", "authority_id"], ascending=[False, True]).head(top)
    keep = df.groupby("year")["cited_by"].sum().sort_values(ascending=False).head(max_years).index
    return df[df["year"].isin(keep)].reset_index(drop=True)


def first_page_text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        t = doc[0].get_text()
    return re.sub(r"\n(?:[A-H]\n)+", "\n", t)            # margin letters, as in bench_sampler


def parse_row(aid: str, year: int, pdf: bytes) -> dict:
    try:
        r = parse_bench(first_page_text(pdf))
    except Exception as e:                                # corrupt or empty PDF
        return {"authority_id": aid, "year": year, "status": "pdf_error", "bench_size": "", "judges": "",
                "flags": "", "raw": str(e)[:80]}
    return {"authority_id": aid, "year": year, "status": r.status,
            "bench_size": str(r.bench_size) if r.bench_size else "", "judges": " | ".join(r.judges),
            "flags": ",".join(r.flags), "raw": (r.raw or "")[:200]}


def read_tar(path: Path, year: int, need: set, raw_root: Path) -> list:
    """Take only the needed PDFs out of one year's tar, save them under raw_root, parse their first page."""
    found = {}
    with tarfile.open(path) as tf:
        for m in tf:
            name = Path(m.name).name
            if m.isfile() and name.endswith("_EN.pdf") and name[:-7] in need:
                found[name[:-7]] = tf.extractfile(m).read()
                if len(found) == len(need):
                    break
    rows = []
    for aid in sorted(need):
        if aid not in found:
            rows.append({"authority_id": aid, "year": year, "status": "not_in_tar", "bench_size": "", "judges": "",
                         "flags": "", "raw": ""})
            continue
        out = raw_root / f"year={year}" / "english" / f"{aid}_EN.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(found[aid])
        rows.append(parse_row(aid, year, found[aid]))
    return rows


def load_csv() -> pd.DataFrame:
    return pd.read_csv(CSV, dtype=str).fillna("") if CSV.exists() else pd.DataFrame(columns=COLS)


def save_rows(rows: list) -> None:
    df = pd.concat([load_csv(), pd.DataFrame(rows, columns=COLS).astype(str)], ignore_index=True)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    df.drop_duplicates("authority_id", keep="last").to_csv(CSV, index=False)


TITLE_TOKEN = re.compile(r"\b(?:CJI|CJL|CJ|ACJ)\b", re.I)


def bench_plausible(size: int, judges: list) -> bool:
    """A 1-judge bench is almost always a truncated header; a title (CJI) left inside a name means the split went wrong."""
    return size >= 2 and not any(TITLE_TOKEN.search(j) for j in judges)


def write_bench(db, df: pd.DataFrame):
    """Apply plausible 'ok' rows to authority_registry where the bench is still unknown.
    Implausible rows of this CSV stay unknown, and a value an earlier --write stored for them is reset.
    Returns (updated, skipped_no_tail)."""
    ok = df[(df["status"] == "ok") & (df["bench_size"] != "")]
    no_tail = ok["flags"].str.contains("no_tail")
    skipped = int(no_tail.sum())
    ok = ok[~no_tail]
    plaus = pd.Series([bench_plausible(int(float(s)), j.split(" | ")) for s, j in zip(ok["bench_size"], ok["judges"])],
                      index=ok.index, dtype=bool)
    bad_ids = list(ok.loc[~plaus, "authority_id"])
    if bad_ids:
        db.register("bad", pd.DataFrame({"authority_id": bad_ids}))
        db.execute("""UPDATE authority_registry SET judges = NULL, bench_size = NULL, bench_size_known = FALSE,
                      bench_size_source = NULL, is_constitution_bench = NULL
                      WHERE authority_id IN (SELECT authority_id FROM bad) AND bench_size_source = 'pdf_header_scr'""")
        db.unregister("bad")
        print(f"implausible benches (1 judge, or a title inside a name): {len(bad_ids)} -> left unknown, any stored value reset")
    ok = ok[plaus]
    known = {r[0] for r in db.execute("SELECT authority_id FROM authority_registry WHERE COALESCE(bench_size_known, FALSE)").fetchall()}
    ok = ok[~ok["authority_id"].isin(known)]
    if ok.empty:
        return 0, skipped
    sizes = ok["bench_size"].map(lambda x: int(float(x)))
    upd = pd.DataFrame({"authority_id": ok["authority_id"].values,
                        "judges": [j.split(" | ") for j in ok["judges"]],
                        "bench_size": sizes.values,
                        "bench_size_known": True,
                        "bench_size_source": "pdf_header_scr",
                        "is_constitution_bench": (sizes >= CONSTITUTION_MIN).values})
    db.register("upd", upd)
    db.execute("""
        UPDATE authority_registry AS r SET
            judges = CAST(u.judges AS VARCHAR[]), bench_size = u.bench_size, bench_size_known = u.bench_size_known,
            bench_size_source = u.bench_size_source, is_constitution_bench = u.is_constitution_bench
        FROM upd AS u WHERE r.authority_id = u.authority_id""")
    db.unregister("upd")
    return len(upd), skipped


def selftest() -> int:
    def make_pdf(text: str) -> bytes:
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), text)
        b = doc.tobytes()
        doc.close()
        return b

    good = make_pdf("FEBRUARY 10, 1970\n[S. M. SIKRI, J. C. SHAH AND G. K. MITTER, JJ.]\nPenal Code")
    bad = make_pdf("nothing useful on this page")
    with tempfile.TemporaryDirectory() as d:
        tp, raw = Path(d) / "y.tar", Path(d) / "raw"
        with tarfile.open(tp, "w") as tf:
            for name, data in [("english/A1_EN.pdf", good), ("A2_EN.pdf", bad), ("OTHER_EN.pdf", good)]:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        rows = {r["authority_id"]: r for r in read_tar(tp, 1970, {"A1", "A2", "MISSING"}, raw)}
        saved = (raw / "year=1970" / "english" / "A1_EN.pdf").exists()

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE authority_registry (authority_id VARCHAR, year INTEGER, bench_size_known BOOLEAN)")
    con.execute("INSERT INTO authority_registry VALUES ('T1',1970,NULL),('T2',1971,FALSE),('T3',1972,TRUE),('T4',1970,FALSE),('T5',NULL,NULL)")
    con.execute("CREATE TABLE citation_edge (source VARCHAR, target VARCHAR, mentions INTEGER, target_in_tier2 BOOLEAN)")
    con.execute("INSERT INTO citation_edge VALUES ('S1','T1',1,false),('S2','T1',1,false),('S3','T1',1,false),"
                "('S1','T2',1,false),('S1','T3',1,false),('S1','T4',1,false),('S1','T5',1,false)")
    p = plan(con, 10, 10, {"T4"})
    p1 = plan(con, 10, 1, set())

    db = duckdb.connect(":memory:")
    db.execute("""CREATE TABLE authority_registry (authority_id VARCHAR, judges VARCHAR[], bench_size INTEGER,
                  bench_size_known BOOLEAN, bench_size_source VARCHAR, is_constitution_bench BOOLEAN)""")
    db.execute("INSERT INTO authority_registry VALUES ('A',NULL,NULL,NULL,NULL,NULL),('B',['X','Y','Z'],3,TRUE,'manual',FALSE),"
               "('C',NULL,NULL,NULL,NULL,NULL),('D',NULL,NULL,NULL,NULL,NULL),"
               "('E',['solo'],1,TRUE,'pdf_header_scr',FALSE),('F',['L','CJI M','K','J'],4,TRUE,'pdf_header_scr',FALSE),"
               "('G',['P','Q'],2,TRUE,'pdf_header_scr',FALSE)")
    w = pd.DataFrame([
        {"authority_id": "A", "status": "ok", "bench_size": "5", "judges": "a | b | c | d | e", "flags": ""},
        {"authority_id": "B", "status": "ok", "bench_size": "2", "judges": "p | q", "flags": ""},
        {"authority_id": "C", "status": "ok", "bench_size": "2", "judges": "p | q", "flags": "no_tail"},
        {"authority_id": "D", "status": "no_bracket", "bench_size": "", "judges": "", "flags": ""},
        {"authority_id": "E", "status": "ok", "bench_size": "1", "judges": "solo", "flags": ""},
        {"authority_id": "F", "status": "ok", "bench_size": "4", "judges": "L | CJI M | K | J", "flags": ""},
        {"authority_id": "G", "status": "ok", "bench_size": "2", "judges": "P | Q", "flags": ""}])
    n, skipped = write_bench(db, w)
    reg = {r[0]: r[1:] for r in db.execute("SELECT authority_id, bench_size, bench_size_known, is_constitution_bench FROM authority_registry").fetchall()}

    checks = [
        ("a good header is parsed from the tar", rows["A1"]["status"] == "ok" and rows["A1"]["bench_size"] == "3"),
        ("a page without a bench is not guessed", rows["A2"]["status"] in ("no_date", "no_bracket")),
        ("a PDF missing from the tar is reported", rows["MISSING"]["status"] == "not_in_tar"),
        ("only needed PDFs are taken and saved", "OTHER" not in rows and saved),
        ("plan: unknown benches only, most cited first, done ones skipped", list(p.authority_id) == ["T1", "T2"]),
        ("plan: max-years keeps the year with most citations", list(p1.authority_id) == ["T1", "T4"]),
        ("write: an unknown bench is filled", reg["A"] == (5, True, True)),
        ("write: a known bench is never overwritten", reg["B"] == (3, True, False)),
        ("write: no_tail rows stay unknown", reg["C"][0] is None and skipped == 1),
        ("write: a failed parse stays unknown", reg["D"][0] is None and n == 1),
        ("write: a 1-judge bench is reset to unknown", reg["E"][0] is None and reg["E"][1] is False),
        ("write: a title glued into a name is reset to unknown", reg["F"][0] is None and reg["F"][1] is False),
        ("write: a plausible stored bench is left alone", reg["G"] == (2, True, False)),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0
def report(df: pd.DataFrame) -> None:
    if df.empty:
        return
    print("\nparse status by year:")
    print(pd.crosstab(df["year"], df["status"]).to_string())
    ok = df[df["status"] == "ok"]
    print("\nbench sizes parsed:", ok["bench_size"].value_counts().sort_index().to_dict(),
          "| of which no_tail:", int(ok["flags"].str.contains("no_tail").sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--max-years", type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    if a.write:
        df = load_csv()
        if df.empty:
            sys.exit(f"{CSV} not found or empty: run --fetch first")
        db = duckdb.connect(DB_PATH)
        before = db.execute("SELECT COUNT(*) FILTER (WHERE bench_size_known) FROM authority_registry").fetchall()[0][0]
        n, skipped = write_bench(db, df)
        after = db.execute("SELECT COUNT(*) FILTER (WHERE bench_size_known) FROM authority_registry").fetchall()[0][0]
        db.close()
        print(f"updated {n:,} authorities | skipped {skipped:,} no_tail rows (left unknown) | registry bench_known: {before:,} -> {after:,}")
        return

    con = duckdb.connect(DB_PATH, read_only=True)
    p = plan(con, a.top, a.max_years, set(load_csv()["authority_id"]))
    con.close()
    if p.empty:
        sys.exit("nothing to do: no unknown-bench authorities left in the plan")
    per_year = p.groupby("year").agg(pdfs=("authority_id", "count"), citations=("cited_by", "sum")).sort_values("citations", ascending=False)
    print(f"{len(p)} authorities in {len(per_year)} years (each year = one tar of roughly 300 MB; 1975 was 302 MB):")
    print(per_year.to_string())
    if not a.fetch:
        print("\nplan only. Add --fetch to download. Change the size with --top and --max-years.")
        return

    cited = dict(zip(p["authority_id"], p["cited_by"]))
    TMP.mkdir(parents=True, exist_ok=True)
    for y, g in p.groupby("year"):
        y, need = int(y), set(g["authority_id"])
        tar = TMP / f"{y}.tar"
        print(f"\nyear {y}: downloading tar, looking for {len(need)} PDFs ...")
        try:
            subprocess.run(["aws", "s3", "cp", S3.format(y=y), str(tar), "--no-sign-request", "--region", "ap-south-1",
                            "--only-show-errors"], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  download failed for {y}: {e}")
            tar.unlink(missing_ok=True)
            continue
        rows = read_tar(tar, y, need, RAW_ROOT)
        tar.unlink(missing_ok=True)
        for r in rows:
            r["cited_by"] = cited[r["authority_id"]]
        save_rows(rows)
        print(f"  parsed {len(rows)}: " + ", ".join(f"{k} {v}" for k, v in pd.Series([r['status'] for r in rows]).value_counts().items()))
    report(load_csv())
    print(f"\nsaved {CSV}. Nothing is in the registry yet: back it up, then run --write.")


if __name__ == "__main__":
    main()