#!/usr/bin/env python3
"""
Walk-forward backtest of tennis sets / total-games predictions.

Reads Jeff Sackmann-format files (atp_matches_YYYY.csv, wta_matches_YYYY.csv).
For every match it predicts using ONLY earlier matches, then compares with what
happened. Then it simulates the "4-leg multi" slip: for each slate (a tournament
round) pick the 4 most-probable legs from 4 different matches and see how often
the whole multi lands vs what the model said.

Usage:
  python3 backtest.py --data /path/to/csvs --start 2023 --end 2025
"""
import argparse, csv, glob, os, re, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/claude/bet-analyser")
import tennis_model as T

DECAY = 0.985       # per-match decay of a player's serve/return history
PRIOR_PTS = 400.0   # pseudo-points at the tour average (shrinkage)
MIN_PTS = 250.0     # need this many effective points per player before predicting


def parse_score(s):
    """-> (sets, total_games) or None when retired / walkover / unparsable."""
    if not s or re.search(r"[A-Za-z]", s.replace("(", "").replace(")", "")):
        return None
    sets = games = 0
    for tok in s.split():
        tok = re.sub(r"\(\d+\)", "", tok)
        m = re.fullmatch(r"(\d+)-(\d+)", tok)
        if not m:
            return None
        sets += 1
        games += int(m.group(1)) + int(m.group(2))
    return (sets, games) if sets else None


def load(data_dir, start, end):
    rows = []
    for tour in ("atp", "wta"):
        for y in range(start - 1, end + 1):          # one extra year as warm-up history
            p = os.path.join(data_dir, f"{tour}_matches_{y}.csv")
            if not os.path.exists(p):
                p = os.path.join(data_dir, tour, f"{tour}_matches_{y}.csv")   # repo layout: atp/ and wta/ folders
            if not os.path.exists(p):
                continue
            with open(p, newline="", encoding="utf-8", errors="ignore") as f:
                for r in csv.DictReader(f):
                    r["tour"] = tour
                    rows.append(r)
    order = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 6, "F": 7}
    rows = [r for r in rows if r.get("round") in order]          # main-draw rounds only (drops qualifying etc.)
    rows.sort(key=lambda r: (r["tourney_date"], r["tourney_id"], order[r["round"]], int(r.get("match_num") or 0)))
    return rows


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return None


class Stats:
    def __init__(self):
        self.p = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])        # id -> sv, svw, rt, rtw (decayed)
        self.tour = defaultdict(lambda: [0.0, 0.0])               # (tour,surface) -> svpt, svwon

    def f_avg(self, key):
        sv, w = self.tour[key]
        return w / sv if sv > 5000 else (0.64 if key[0] == "atp" else 0.57)

    def est(self, pid, f_avg):
        sv, svw, rt, rtw = self.p[pid]
        if sv < MIN_PTS or rt < MIN_PTS:
            return None
        g_avg = 1 - f_avg
        return ((svw + PRIOR_PTS * f_avg) / (sv + PRIOR_PTS), (rtw + PRIOR_PTS * g_avg) / (rt + PRIOR_PTS))

    def update(self, r):
        keys = (("w_", "l_", r["winner_id"]), ("l_", "w_", r["loser_id"]))
        for me, opp, pid in keys:
            svpt, f1, f2 = num(r, me + "svpt"), num(r, me + "1stWon"), num(r, me + "2ndWon")
            osv, o1, o2 = num(r, opp + "svpt"), num(r, opp + "1stWon"), num(r, opp + "2ndWon")
            if None in (svpt, f1, f2, osv, o1, o2) or svpt <= 0 or osv <= 0:
                return
        for me, opp, pid in keys:
            svpt, sw = num(r, me + "svpt"), num(r, me + "1stWon") + num(r, me + "2ndWon")
            osv, osw = num(r, opp + "svpt"), num(r, opp + "1stWon") + num(r, opp + "2ndWon")
            s = self.p[pid]
            for i in range(4):
                s[i] *= DECAY
            s[0] += svpt; s[1] += sw; s[2] += osv; s[3] += osv - osw
        k = (r["tour"], r["surface"])
        for me in ("w_", "l_"):
            self.tour[k][0] += num(r, me + "svpt"); self.tour[k][1] += num(r, me + "1stWon") + num(r, me + "2ndWon")


def legs_from_dist(d, bo):
    """All (label, prob) legs we might put in a multi. Lines at x.5 near the centre of the distribution."""
    legs = []
    for n in range(bo // 2 + 1, bo + 1):
        legs.append((("sets_eq", n), T.prob_sets(d, n)))
    for k in range(bo // 2 + 1, bo):
        p_over = sum(T.prob_sets(d, n) for n in range(k + 1, bo + 1))
        legs.append((("sets_over", k + .5), p_over)); legs.append((("sets_under", k + .5), 1 - p_over))
    eg = T.expected_games(d)
    for line in [x + .5 for x in range(int(eg) - 9, int(eg) + 10)]:
        p = T.prob_games_over(d, line)
        legs.append((("games_over", line), p)); legs.append((("games_under", line), 1 - p))
    return legs


def leg_hit(label, sets, games):
    kind, v = label
    return {"sets_eq": sets == v, "sets_over": sets > v, "sets_under": sets < v,
            "games_over": games > v, "games_under": games < v}[kind]


def run(args):
    rows = load(args.data, args.start, args.end)
    if not rows:
        sys.exit("no files found in " + args.data)
    st = Stats()
    cache = {}
    preds = []          # one per evaluated match
    pending, last_key = [], None
    for r in rows:
        key = (r["tour"], r["tourney_id"], r["round"])
        if key != last_key:                  # new round: now it is safe to learn from the previous round
            for q in pending:
                st.update(q)
            pending, last_key = [], key
        year = int(r["tourney_date"][:4])
        res = parse_score(r.get("score", ""))
        if year >= args.start and res and r.get("best_of") in ("3", "5"):
            bo = int(r["best_of"])
            a, b = sorted([r["winner_id"], r["loser_id"]])      # A/B by id, NOT by outcome (no leakage)
            fa = st.f_avg((r["tour"], r["surface"]))
            ea, eb = st.est(a, fa), st.est(b, fa)
            if ea and eb:
                pA, pB = T.serve_probs(ea[0], ea[1], eb[0], eb[1], fa)
                fs = "tb7"
                if bo == 5 and r.get("tourney_level") == "G":
                    fs = "tb10"      # all four Slams use a 10-point tie-break at 6-6 in the deciding set since 2022
                key = (round(pA, 3), round(pB, 3), bo, fs)
                if key not in cache:
                    cache[key] = T.averaged(key[0], key[1], bo, fs)
                d = cache[key]
                preds.append({"id": r["tourney_id"], "round": r["round"], "bo": bo, "tour": r["tour"],
                              "d": d, "sets": res[0], "games": res[1]})
        pending.append(r)

    print(f"matches evaluated: {len(preds)}  (tours {sorted(set(p['tour'] for p in preds))})")
    if not preds:
        return

    # ---- 1. calibration of simple legs --------------------------------------------------------
    print("\n[1] Calibration (predicted vs actual) for all candidate legs, bucketed by predicted prob")
    buckets = defaultdict(lambda: [0, 0.0, 0])
    for p in preds:
        for label, pr in legs_from_dist(p["d"], p["bo"]):
            b = min(9, int(pr * 10))
            buckets[b][0] += 1; buckets[b][1] += pr; buckets[b][2] += leg_hit(label, p["sets"], p["games"])
    print("  bucket     legs   avg predicted   actual hit rate")
    for b in sorted(buckets):
        n, sp, h = buckets[b]
        print(f"  {b*10:>2}-{b*10+10:<3}%  {n:>7}   {sp/n:>8.1%}      {h/n:>8.1%}")

    # ---- 2. 4-leg multi simulation -------------------------------------------------------------
    print("\n[2] Daily 4-leg multi: best leg per match, top-4 distinct matches in each tournament round")
    slates = defaultdict(list)
    for p in preds:
        ok = [x for x in legs_from_dist(p["d"], p["bo"]) if x[1] <= args.max_leg]   # legs priced too short are not worth betting
        if not ok:
            continue
        best = max(ok, key=lambda x: x[1])
        slates[(p["id"], p["round"])].append((best[1], leg_hit(best[0], p["sets"], p["games"]), best[0]))
    multis = []
    for key, legs in slates.items():
        if len(legs) < 4:
            continue
        top = sorted(legs, key=lambda x: -x[0])[:4]
        joint = 1.0
        for pr, _, _ in top:
            joint *= pr
        multis.append((joint, all(h for _, h, _ in top), [pr for pr, _, _ in top]))
    print(f"  slates with >=4 matches: {len(multis)}")
    if multis:
        avg_pred = sum(m[0] for m in multis) / len(multis)
        act = sum(m[1] for m in multis) / len(multis)
        print(f"  model's average joint probability: {avg_pred:.1%}   actual multi hit rate: {act:.1%}")
        for thr in (0.5, 0.6, 0.7):
            sub = [m for m in multis if m[0] >= thr]
            if sub:
                print(f"  slates where model joint >= {thr:.0%}: {len(sub):>4}   predicted {sum(m[0] for m in sub)/len(sub):.1%}   actual {sum(m[1] for m in sub)/len(sub):.1%}")
            else:
                print(f"  slates where model joint >= {thr:.0%}: none")
        legp = [p for m in multis for p in m[2]]
        print(f"  average leg probability in these multis: {sum(legp)/len(legp):.1%}")
        print(f"  average FAIR multi price (1/joint, before bookmaker margin): {sum(1/m[0] for m in multis)/len(multis):.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--max-leg", type=float, default=0.85,
                    help="ignore legs the model rates above this probability (bookmakers pay almost nothing on them)")
    run(ap.parse_args())
