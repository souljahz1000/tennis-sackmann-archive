#!/usr/bin/env python3
"""
Point-based Markov model for tennis matches.

Inputs are each player's probability of winning a point on their own serve
(pA, pB). From that the model computes, exactly (no simulation):
  - match win probability
  - distribution of the set score (2-0, 2-1, 3-0, ...)
  - distribution of total games (for over/under lines)

Serve order, tie-breaks and deciding-set rules are modelled. Estimating pA and
pB from stats uses the Klaassen-Magnus approach (serve strength adjusted by the
opponent's return strength against tour averages).

Usage example:
  python3 tennis_model.py --fA 0.68 --gA 0.40 --fB 0.64 --gB 0.37 --best-of 3
"""
import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache

FINAL_SETS = {
    # name: (tie-break points, games at which the tie-break is played)
    "tb7": (7, 6),            # ordinary 7-point tie-break at 6-6
    "tb10": (10, 6),          # 10-point tie-break at 6-6 (AO, French Open, US Open deciding set)
    "wimbledon": (7, 12),     # 7-point tie-break at 12-12
    "advantage": (7, 40),     # effectively no tie-break
}


def other(s):
    return "B" if s == "A" else "A"


def game_win(p):
    """Probability the server wins a game when winning each point with prob p."""
    q = 1 - p
    return p**4 * (1 + 4 * q + 10 * q * q) + 20 * p**3 * q**3 * (p * p / (p * p + q * q))


def tiebreak_win_A(pA, pB, first, target):
    """P(A wins a tie-break to `target` points, win by 2), `first` serves point 1."""
    limit = 2 * target + 60

    @lru_cache(maxsize=None)
    def rec(a, b):
        if a >= target and a - b >= 2:
            return 1.0
        if b >= target and b - a >= 2:
            return 0.0
        n = a + b
        if n > limit:
            return 0.5
        server = first if ((n + 1) // 2) % 2 == 0 else other(first)
        pa = pA if server == "A" else 1 - pB
        return pa * rec(a + 1, b) + (1 - pa) * rec(a, b + 1)

    return rec(0, 0)


def set_outcomes(pA, pB, first, tb_pts, tb_at):
    """
    Distribution over how a set ends, given who serves its first game.
    Returns {(winner, gamesA, gamesB, next_first_server): prob}.
    """
    gA, gB = game_win(pA), game_win(pB)
    out = defaultdict(float)
    states = {(0, 0): 1.0}
    max_n = 2 * tb_at + 2
    for n in range(max_n + 1):
        nxt = defaultdict(float)
        server = first if n % 2 == 0 else other(first)
        for (a, b), pr in states.items():
            if a >= 6 and a - b >= 2:
                out[("A", a, b, server)] += pr
                continue
            if b >= 6 and b - a >= 2:
                out[("B", a, b, server)] += pr
                continue
            if a == b == tb_at:
                w = tiebreak_win_A(pA, pB, server, tb_pts)
                nf = other(server)
                out[("A", a + 1, b, nf)] += pr * w
                out[("B", a, b + 1, nf)] += pr * (1 - w)
                continue
            pa_game = gA if server == "A" else 1 - gB
            nxt[(a + 1, b)] += pr * pa_game
            nxt[(a, b + 1)] += pr * (1 - pa_game)
        states = nxt
        if not states:
            break
    return out


def match_distribution(pA, pB, best_of=3, first="A", final_set="tb7"):
    """
    Exact match distribution.
    Returns dict with win_A, scores {(setsA,setsB): prob}, games {total: prob}.
    """
    need = best_of // 2 + 1
    cache = {}

    def sets_for(first_server, deciding):
        key = (first_server, deciding)
        if key not in cache:
            tb_pts, tb_at = FINAL_SETS[final_set] if deciding else (7, 6)
            cache[key] = set_outcomes(pA, pB, first_server, tb_pts, tb_at)
        return cache[key]

    # state: (setsA, setsB, first_server, games_so_far) -> prob
    states = {(0, 0, first, 0): 1.0}
    scores = defaultdict(float)
    games = defaultdict(float)
    win_A = 0.0
    while states:
        nxt = defaultdict(float)
        for (sa, sb, f, g), pr in states.items():
            deciding = (sa == need - 1 and sb == need - 1)
            for (w, ga, gb, nf), ps in sets_for(f, deciding).items():
                p = pr * ps
                nsa, nsb = sa + (w == "A"), sb + (w == "B")
                ng = g + ga + gb
                if nsa == need or nsb == need:
                    scores[(nsa, nsb)] += p
                    games[ng] += p
                    if nsa == need:
                        win_A += p
                else:
                    nxt[(nsa, nsb, nf, ng)] += p
        states = nxt
    return {"win_A": win_A, "scores": dict(scores), "games": dict(games)}


def averaged(pA, pB, best_of=3, final_set="tb7"):
    """Average over who serves first (the toss is not known in advance)."""
    r1 = match_distribution(pA, pB, best_of, "A", final_set)
    r2 = match_distribution(pA, pB, best_of, "B", final_set)
    out = {"win_A": (r1["win_A"] + r2["win_A"]) / 2, "scores": defaultdict(float), "games": defaultdict(float)}
    for r in (r1, r2):
        for k, v in r["scores"].items():
            out["scores"][k] += v / 2
        for k, v in r["games"].items():
            out["games"][k] += v / 2
    out["scores"], out["games"] = dict(out["scores"]), dict(out["games"])
    return out


def serve_probs(fA, gA, fB, gB, f_avg=0.64):
    """
    Klaassen-Magnus: P(A wins point on A's serve) = f_avg + (fA - f_avg) - (gB - g_avg)
    fX = share of own service points won, gX = share of return points won.
    g_avg = 1 - f_avg (what the average returner wins).
    """
    g_avg = 1 - f_avg
    pA = f_avg + (fA - f_avg) - (gB - g_avg)
    pB = f_avg + (fB - f_avg) - (gA - g_avg)
    return min(0.95, max(0.3, pA)), min(0.95, max(0.3, pB))


def calibrate_to_win_prob(pA, pB, target, best_of=3, final_set="tb7"):
    """
    Shift pA up and pB down by the same amount until the match win prob equals
    `target`. Keeps the serve-strength structure but pins the overall win
    probability to an outside view (market price, Elo, or a blend).
    """
    lo, hi = -0.15, 0.15
    for _ in range(40):
        mid = (lo + hi) / 2
        w = averaged(min(.95, max(.3, pA + mid)), min(.95, max(.3, pB - mid)), best_of, final_set)["win_A"]
        if w < target:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    return min(.95, max(.3, pA + d)), min(.95, max(.3, pB - d))


def prob_games_over(dist, line):
    return sum(p for g, p in dist["games"].items() if g > line)


def prob_sets(dist, n):
    return sum(p for (a, b), p in dist["scores"].items() if a + b == n)


def expected_games(dist):
    return sum(g * p for g, p in dist["games"].items())


# --------------------------------------------------------------------------
# Independent Monte Carlo used only to verify the exact calculation above.
# --------------------------------------------------------------------------
def simulate(pA, pB, best_of=3, final_set="tb7", n=40000, seed=1):
    rnd = random.Random(seed)
    need = best_of // 2 + 1

    def point(server):
        return rnd.random() < (pA if server == "A" else 1 - pB)  # True -> A wins point

    def play_game(server):
        a = b = 0
        while True:
            if point(server):
                a += 1
            else:
                b += 1
            if a >= 4 and a - b >= 2:
                return True
            if b >= 4 and b - a >= 2:
                return False

    def play_tb(first, target):
        a = b = 0
        while True:
            m = a + b
            server = first if ((m + 1) // 2) % 2 == 0 else other(first)
            if point(server):
                a += 1
            else:
                b += 1
            if a >= target and a - b >= 2:
                return True
            if b >= target and b - a >= 2:
                return False

    def play_set(first, tb_pts, tb_at):
        a = b = 0
        server = first
        while True:
            if a == b == tb_at:
                if play_tb(server, tb_pts):
                    a += 1
                else:
                    b += 1
                server = other(server)
                return a > b, a + b, server
            if play_game(server):
                a += 1
            else:
                b += 1
            server = other(server)
            if a >= 6 and a - b >= 2:
                return True, a + b, server
            if b >= 6 and b - a >= 2:
                return False, a + b, server

    wins = 0
    tot_games = 0
    set_counts = defaultdict(int)
    for i in range(n):
        first = "A" if i % 2 == 0 else "B"
        sa = sb = g = 0
        while sa < need and sb < need:
            deciding = sa == need - 1 and sb == need - 1
            tb_pts, tb_at = FINAL_SETS[final_set] if deciding else (7, 6)
            a_won, ng, first = play_set(first, tb_pts, tb_at)
            g += ng
            if a_won:
                sa += 1
            else:
                sb += 1
        wins += sa == need
        tot_games += g
        set_counts[sa + sb] += 1
    return {"win_A": wins / n, "exp_games": tot_games / n, "sets": {k: v / n for k, v in set_counts.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fA", type=float, required=True, help="A: share of own service points won")
    ap.add_argument("--gA", type=float, required=True, help="A: share of return points won")
    ap.add_argument("--fB", type=float, required=True)
    ap.add_argument("--gB", type=float, required=True)
    ap.add_argument("--f-avg", type=float, default=0.64, help="tour-average serve points won (ATP hard ~0.64, WTA ~0.57)")
    ap.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    ap.add_argument("--final-set", default="tb7", choices=list(FINAL_SETS))
    ap.add_argument("--target-win", type=float, help="pin P(A wins) to this value (e.g. a blend of model and market)")
    ap.add_argument("--lines", default="", help="comma-separated total-games lines, e.g. 21.5,22.5")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    pA, pB = serve_probs(a.fA, a.gA, a.fB, a.gB, a.f_avg)
    if a.target_win is not None:
        pA, pB = calibrate_to_win_prob(pA, pB, a.target_win, a.best_of, a.final_set)
    d = averaged(pA, pB, a.best_of, a.final_set)
    lines = [float(x) for x in a.lines.split(",") if x] or [round(expected_games(d)) - 0.5, round(expected_games(d)) + 0.5]
    res = {
        "pA_serve": round(pA, 4), "pB_serve": round(pB, 4),
        "win_A": round(d["win_A"], 4), "win_B": round(1 - d["win_A"], 4),
        "expected_games": round(expected_games(d), 2),
        "sets": {str(n): round(prob_sets(d, n), 4) for n in range(a.best_of // 2 + 1, a.best_of + 1)},
        "scores": {f"{x}-{y}": round(p, 4) for (x, y), p in sorted(d["scores"].items())},
        "games_over": {str(l): round(prob_games_over(d, l), 4) for l in lines},
    }
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Serve-point win prob: A {pA:.3f}, B {pB:.3f}")
        print(f"Match win: A {res['win_A']:.1%}, B {res['win_B']:.1%}")
        print("Set scores (A-B): " + ", ".join(f"{k} {v:.1%}" for k, v in res["scores"].items()))
        print("Number of sets: " + ", ".join(f"{k} sets {v:.1%}" for k, v in res["sets"].items()))
        print(f"Expected total games: {res['expected_games']}")
        for l, p in res["games_over"].items():
            print(f"  Over {l} games: {p:.1%}  (Under {1 - p:.1%})")


if __name__ == "__main__":
    main()
