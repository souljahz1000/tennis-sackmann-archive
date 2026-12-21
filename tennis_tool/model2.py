#!/usr/bin/env python3
"""
Tunable walk-forward tennis model (v2).

Adds to v1: surface-specific player stats, tunable decay and shrinkage,
serve-strength uncertainty (fatter tails), and an isotonic calibration map.
"""
import os, sys, bisect
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/claude/bet-analyser")
import tennis_model as T
from backtest import load, parse_score, num, legs_from_dist, leg_hit

SURF = lambda s: s if s in ("Hard", "Clay", "Grass") else "Hard"
DEFAULT = dict(decay=0.985, prior=400.0, lam=0.0, sigma=0.0, min_pts=250.0)


class Players:
    def __init__(self, P):
        self.P = P
        self.s = defaultdict(lambda: {k: [0.0] * 4 for k in ("all", "Hard", "Clay", "Grass")})
        self.tour = defaultdict(lambda: [0.0, 0.0])

    def f_avg(self, tour, surf):
        sv, w = self.tour[(tour, surf)]
        return w / sv if sv > 5000 else (0.64 if tour == "atp" else 0.57)

    def est(self, pid, surf, fa):
        d = self.s[pid]
        a, x = d["all"], d[surf]
        if a[0] < self.P["min_pts"] or a[2] < self.P["min_pts"]:
            return None
        lam, pr = self.P["lam"], self.P["prior"]
        sv, svw = a[0] + lam * x[0], a[1] + lam * x[1]
        rt, rtw = a[2] + lam * x[2], a[3] + lam * x[3]
        return ((svw + pr * fa) / (sv + pr), (rtw + pr * (1 - fa)) / (rt + pr))

    def update(self, r):
        sides = (("w_", "l_", r["winner_id"]), ("l_", "w_", r["loser_id"]))
        for me, opp, _ in sides:
            if any(num(r, me + k) is None for k in ("svpt", "1stWon", "2ndWon")) or num(r, me + "svpt") <= 0:
                return
        surf = SURF(r["surface"])
        for me, opp, pid in sides:
            svpt, sw = num(r, me + "svpt"), num(r, me + "1stWon") + num(r, me + "2ndWon")
            osv, osw = num(r, opp + "svpt"), num(r, opp + "1stWon") + num(r, opp + "2ndWon")
            d = self.s[pid]
            for arr in d.values():
                for i in range(4):
                    arr[i] *= self.P["decay"]
            for key in ("all", surf):
                a = d[key]
                a[0] += svpt; a[1] += sw; a[2] += osv; a[3] += osv - osw
        k = (r["tour"], surf)
        for me in ("w_", "l_"):
            self.tour[k][0] += num(r, me + "svpt"); self.tour[k][1] += num(r, me + "1stWon") + num(r, me + "2ndWon")


_cache = {}
GH = [(0.0, 2 / 3), (3 ** 0.5, 1 / 6), (-(3 ** 0.5), 1 / 6)]       # 3-point Gauss-Hermite for N(0,1)


def dist(pA, pB, bo, fs, sigma):
    key = (round(pA, 2), round(pB, 2), bo, fs, sigma)
    if key in _cache:
        return _cache[key]
    if sigma <= 0:
        d = T.averaged(key[0], key[1], bo, fs)
    else:
        d = {"win_A": 0.0, "scores": defaultdict(float), "games": defaultdict(float)}
        for za, wa in GH:
            for zb, wb in GH:
                a = min(.95, max(.3, key[0] + za * sigma)); b = min(.95, max(.3, key[1] + zb * sigma))
                sub = T.averaged(round(a, 2), round(b, 2), bo, fs)
                w = wa * wb
                d["win_A"] += w * sub["win_A"]
                for k, v in sub["scores"].items(): d["scores"][k] += w * v
                for k, v in sub["games"].items(): d["games"][k] += w * v
        d["scores"], d["games"] = dict(d["scores"]), dict(d["games"])
    _cache[key] = d
    return d


def predict_all(rows, P, start):
    """Walk forward. Returns list of per-match records for matches from `start` year on."""
    pl, out, pending, last = Players(P), [], [], None
    for r in rows:
        key = (r["tour"], r["tourney_id"], r["round"])
        if key != last:
            for q in pending: pl.update(q)
            pending, last = [], key
        res = parse_score(r.get("score", ""))
        if int(r["tourney_date"][:4]) >= start and res and r.get("best_of") in ("3", "5"):
            bo, surf = int(r["best_of"]), SURF(r["surface"])
            a, b = sorted([r["winner_id"], r["loser_id"]])
            fa = pl.f_avg(r["tour"], surf)
            ea, eb = pl.est(a, surf, fa), pl.est(b, surf, fa)
            if ea and eb:
                pA, pB = T.serve_probs(ea[0], ea[1], eb[0], eb[1], fa)
                fs = "tb10" if r.get("tourney_level") == "G" else "tb7"   # Slams: 10-pt deciding-set tie-break (men and women)
                out.append({"year": int(r["tourney_date"][:4]), "id": r["tourney_id"], "round": r["round"], "bo": bo,
                            "d": dist(pA, pB, bo, fs, P["sigma"]), "sets": res[0], "games": res[1]})
        pending.append(r)
    return out


def std_legs(d, bo):
    """A handful of main-line-style legs near 50/50, for tuning (not for betting)."""
    eg = T.expected_games(d)
    base = int(eg) + .5
    legs = [(("games_over", base + k), T.prob_games_over(d, base + k)) for k in (-2, 0, 2)]
    if bo == 3:
        legs.append((("sets_eq", 3), T.prob_sets(d, 3)))
    else:
        legs += [(("sets_eq", 5), T.prob_sets(d, 5)), (("sets_over", 3.5), T.prob_sets(d, 4) + T.prob_sets(d, 5))]
    return legs


def logloss(preds, cal=None):
    import math
    tot = n = 0
    for p in preds:
        for lab, pr in std_legs(p["d"], p["bo"]):
            if cal: pr = cal(pr)
            pr = min(.999, max(.001, pr))
            h = leg_hit(lab, p["sets"], p["games"])
            tot += -math.log(pr if h else 1 - pr); n += 1
    return tot / n


def fit_calibration(preds, width=0.02):
    """Isotonic (pool-adjacent-violators) map from predicted leg prob -> observed hit rate."""
    nb = int(1 / width)
    n = [0] * nb; s = [0.0] * nb; h = [0] * nb
    for p in preds:
        for lab, pr in legs_from_dist(p["d"], p["bo"]):
            b = min(nb - 1, int(pr / width))
            n[b] += 1; s[b] += pr; h[b] += leg_hit(lab, p["sets"], p["games"])
    blocks = [[n[i], h[i], s[i]] for i in range(nb) if n[i] >= 30]
    xs = [b[2] / b[0] for b in blocks]
    # PAV on hit rate
    st = [[b[0], b[1]] for b in blocks]; cnt = [1] * len(st)
    i = 0
    while i < len(st) - 1:
        if st[i][1] / st[i][0] > st[i + 1][1] / st[i + 1][0]:
            st[i] = [st[i][0] + st[i + 1][0], st[i][1] + st[i + 1][1]]; cnt[i] += cnt[i + 1]
            del st[i + 1], cnt[i + 1]; i = max(0, i - 1)
        else:
            i += 1
    ys = []
    for (nn, hh), c in zip(st, cnt):
        ys += [hh / nn] * c
    ys = ys[:len(xs)]

    def f(p):
        if p <= xs[0]: return ys[0] * p / xs[0] if xs[0] > 0 else ys[0]
        if p >= xs[-1]: return ys[-1] + (1 - ys[-1]) * (p - xs[-1]) / max(1e-9, 1 - xs[-1])
        j = bisect.bisect_left(xs, p)
        x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        return y0 + (y1 - y0) * (p - x0) / (x1 - x0)
    return f
