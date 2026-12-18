"""Agreement between manual labels and the automatic classification (validation rounds).

    uv run python scripts/validation_agreement.py

Round 1: two coders labeled the same stratified sample of 87 detected relations (seed 261004) in
blind mode, in a local comparison viewer that is not part of this repository. Coder 1 labeled on
2026-10-04, coder 2 on 2026-12-14/15 with the same frozen viewer (sha256 fb1f4433...). Each label
records the coder's *first* verdict, given before the machine verdict was shown; statistics use it.
Case C073 is excluded: the viewer displayed an emptied template revision for it (a display error),
so its verdict does not judge the relation. "Unsure" verdicts are dropped from agreement and kappa.

Inputs: validation/round1/sample_cases.csv (strata, machine verdicts) and labels_coder{1,2}.csv.
Writes to results/validation/:
  round1_agreement.csv   one row per coder: agreement and Cohen's kappa vs. the machine
  round1_by_stratum.csv  per coder and stratum, vs. the machine
  round1_interrater.csv  coder 1 vs. coder 2 (agreement, Cohen's kappa, confusion counts)
  round1_disagreements.csv  cases where the two coders' first verdicts differ
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROUND1 = ROOT / "validation" / "round1"
OUT = ROOT / "results" / "validation"
EXCLUDED = {"C073": "display error: the viewer showed an emptied template revision"}
CODERS = {1: "labels_coder1.csv", 2: "labels_coder2.csv"}


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two binary raters (related / not_related)."""
    po = (a.values == b.values).mean()
    pa, pb = (a == "related").mean(), (b == "related").mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)


def load(cases: pd.DataFrame, coder: int) -> pd.DataFrame:
    labels = pd.read_csv(ROUND1 / CODERS[coder])
    d = cases[["case_id", "stratum", "machine_verdict"]].merge(
        labels[["case_id", "first_verdict", "verdict", "blind_at_label"]], on="case_id", how="left")
    d["excluded"] = d.case_id.map(EXCLUDED)
    return d


def vs_machine(d: pd.DataFrame, coder: int) -> tuple[dict, pd.DataFrame]:
    used = d[d.excluded.isna() & d.first_verdict.notna()]
    comp = used[used.first_verdict != "unsure"]
    agree = comp.first_verdict == comp.machine_verdict
    row = {
        "round": 1, "coder": coder, "cases": len(d), "labeled": int(d.first_verdict.notna().sum()),
        "excluded": len(d) - len(used), "unsure": int((used.first_verdict == "unsure").sum()),
        "compared": len(comp), "agree": int(agree.sum()), "agreement": round(agree.mean(), 4),
        "cohen_kappa_vs_machine": round(kappa(comp.first_verdict, comp.machine_verdict), 4),
        "all_blind": bool(used.blind_at_label.astype(str).str.lower().eq("true").all()),
        "changed_after_reveal": int((used.first_verdict != used.verdict).sum()),
    }
    u = used.assign(agree=used.first_verdict == used.machine_verdict, unsure=used.first_verdict == "unsure")
    u["disagree"] = ~u.agree & ~u.unsure
    by = u.groupby(["stratum", "machine_verdict"]).agg(cases=("case_id", "size"), agree=("agree", "sum"),
                                                        disagree=("disagree", "sum"), unsure=("unsure", "sum")).reset_index()
    by.insert(0, "coder", coder)
    print(f"\n== coder {coder} vs. machine")
    print(pd.crosstab(comp.first_verdict, comp.machine_verdict).to_string())
    return row, by


def interrater(d1: pd.DataFrame, d2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = d1.merge(d2[["case_id", "first_verdict"]], on="case_id", suffixes=("_c1", "_c2"))
    both = m[m.excluded.isna() & m.first_verdict_c1.notna() & m.first_verdict_c2.notna()]
    sure = both[(both.first_verdict_c1 != "unsure") & (both.first_verdict_c2 != "unsure")]
    agree = sure.first_verdict_c1 == sure.first_verdict_c2
    ct = pd.crosstab(sure.first_verdict_c1, sure.first_verdict_c2)
    cell = lambda r, c: int(ct.loc[r, c]) if r in ct.index and c in ct.columns else 0
    row = pd.DataFrame([{
        "round": 1, "labeled_by_both": len(both), "unsure_either": len(both) - len(sure),
        "compared": len(sure), "agree": int(agree.sum()), "agreement": round(agree.mean(), 4),
        "cohen_kappa": round(kappa(sure.first_verdict_c1, sure.first_verdict_c2), 4),
        "both_related": cell("related", "related"), "c1_related_c2_not": cell("related", "not_related"),
        "c1_not_c2_related": cell("not_related", "related"), "both_not_related": cell("not_related", "not_related"),
    }])
    dis = both[both.first_verdict_c1 != both.first_verdict_c2][
        ["case_id", "stratum", "machine_verdict", "first_verdict_c1", "first_verdict_c2"]]
    print("\n== coder 1 vs. coder 2 (rows: coder 1)")
    print(ct.to_string())
    return row, dis


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(ROUND1 / "sample_cases.csv")
    data = {c: load(cases, c) for c in CODERS}
    rows, bys = zip(*(vs_machine(data[c], c) for c in CODERS))
    overall, by = pd.DataFrame(rows), pd.concat(bys, ignore_index=True)
    inter, dis = interrater(data[1], data[2])
    overall.to_csv(OUT / "round1_agreement.csv", index=False)
    by.to_csv(OUT / "round1_by_stratum.csv", index=False)
    inter.to_csv(OUT / "round1_interrater.csv", index=False)
    dis.to_csv(OUT / "round1_disagreements.csv", index=False)
    print("\n", overall.T.to_string(header=False), sep="")
    print("\n", inter.T.to_string(header=False), sep="")
    print("\n", dis.to_string(index=False), sep="")


if __name__ == "__main__":
    main()
