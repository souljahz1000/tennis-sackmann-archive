#!/usr/bin/env python3
"""
Australian Open pick generator.

  python3 ao_picks.py --data real --matches ao_matches.csv [--cap 0.88] [--out ao_picks.md]

ao_matches.csv columns:  tour,player_a,player_b,surface,best_of,round[,level]
  tour = atp | wta, surface = Hard, best_of = 3 or 5, level = G for Slams (default G)

Stats are learned from every match in --data (walk-forward, same tuned settings as the backtest),
then each upcoming match gets calibrated sets / total-games leg probabilities and a suggested 4-leg multi.
"""
import argparse, csv, json, os, sys, unicodedata
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model2 as M
import tennis_model as T
from backtest import legs_from_dist

def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace("-", " ").replace(".", "").split())

def describe(label, bo):
    kind, v = label
    return {"sets_eq": f"Exactly {int(v)} sets", "sets_over": f"Over {v} sets", "sets_under": f"Under {v} sets",
            "games_over": f"Over {v} total games", "games_under": f"Under {v} total games"}[kind]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--matches", required=True)
    ap.add_argument("--cap", type=float, default=0.88); ap.add_argument("--legs-per-match", type=int, default=3)
    ap.add_argument("--out", default="ao_picks.md"); ap.add_argument("--first-year", type=int, default=2023)
    a = ap.parse_args()
    P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_params.json")))
    rows = M.load(a.data, a.first_year, 2100)
    # calibration from walk-forward predictions of the same model
    cal = M.fit_calibration(M.predict_all(rows, P, a.first_year))
    pl = M.Players(P)
    names = {}
    for r in rows:
        pl.update(r)
        names[(r["tour"], norm(r["winner_name"]))] = r["winner_id"]; names[(r["tour"], norm(r["loser_name"]))] = r["loser_id"]
    def find(tour, nm):
        k = (tour, norm(nm))
        if k in names: return names[k]
        last = norm(nm).split()[-1]; init = norm(nm)[0]
        c = {pid for (t, n), pid in names.items() if t == tour and n.split()[-1] == last and n[0] == init}
        return next(iter(c)) if len(c) == 1 else None
    out, cands, skipped = [], [], []
    for m in csv.DictReader(open(a.matches)):
        tour, surf, bo = m["tour"].lower(), M.SURF(m["surface"]), int(m["best_of"])
        ia, ib = find(tour, m["player_a"]), find(tour, m["player_b"])
        if not ia or not ib:
            skipped.append(f'{m["player_a"]} v {m["player_b"]}: player not found in data'); continue
        fa = pl.f_avg(tour, surf)
        ea, eb = pl.est(ia, surf, fa), pl.est(ib, surf, fa)
        if not ea or not eb:
            skipped.append(f'{m["player_a"]} v {m["player_b"]}: not enough recent serve data'); continue
        pA, pB = T.serve_probs(ea[0], ea[1], eb[0], eb[1], fa)
        fs = "tb10" if m.get("level", "G") == "G" else "tb7"
        d = M.dist(pA, pB, bo, fs, P["sigma"])
        legs = sorted([(lab, cal(p)) for lab, p in legs_from_dist(d, bo)], key=lambda x: -x[1])
        ok = [x for x in legs if x[1] <= a.cap]
        sets_dist = {n: T.prob_sets(d, n) for n in range(bo // 2 + 1, bo + 1)}
        title = f'{m["player_a"]} v {m["player_b"]} ({m["round"]}, best of {bo})'
        out.append((title, sets_dist, T.expected_games(d), ok[:a.legs_per_match]))
        if ok: cands.append((ok[0][1], title, ok[0][0], bo))
    md = [f"# Australian Open picks\n", f"Leg cap {a.cap:.0%}. Probabilities are calibrated against 2025-26 results. Each pick lists the minimum decimal odds worth taking.\n"]
    for title, sd, eg, legs in out:
        md.append(f"## {title}")
        md.append("Likely sets: " + ", ".join(f"{n} sets {p:.0%}" for n, p in sd.items()) + f" | expected games {eg:.1f}")
        for lab, p in legs:
            md.append(f"- {describe(lab, 0)}: {p:.1%} (take only at odds of {1/p:.2f} or better)")
        md.append("")
    cands.sort(key=lambda x: -x[0]); top = cands[:4]
    md.append("## Suggested 4-leg multi")
    if len(top) < 4:
        md.append("Fewer than four qualifying matches today: no multi.")
    else:
        j = 1.0
        for p, title, lab, bo in top:
            j *= p; md.append(f"- {title}: **{describe(lab, bo)}** ({p:.1%})")
        md.append(f"\nEstimated chance all four land: **{j:.1%}** (fair price {1/j:.2f}x). " +
                  ("Meets the 60% target." if j >= 0.6 else "Below the 60% target: treat as a lower-confidence multi or skip."))
    if skipped: md += ["", "## Skipped"] + [f"- {s}" for s in skipped]
    open(a.out, "w").write("\n".join(md)); print("\n".join(md))

if __name__ == "__main__": main()
