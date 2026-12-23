"""Synchronization time of random automata under uniform random words.

For each of several random transition tables with distinct targets in each row
the script draws independent random words, records the first time at which all
states have been brought together, and prints the mean divided by n.  A run that
has not synchronized after 40 n steps is counted as unfinished and left out.
Usage: python simulate.py [tables] [words]
"""
import sys
import numpy as np

SEED = 20261222


def table(n, r, rng):
    """n rows, each a uniform ordered choice of r distinct targets."""
    t = rng.integers(n, size=(n, r))
    while True:
        s = np.sort(t, axis=1)
        bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
        if bad.size == 0:
            return t
        t[bad] = rng.integers(n, size=(bad.size, r))


def times(t, words, rng, cap=40):
    """Synchronization times of `words` independent words, -1 if unfinished."""
    n, r = t.shape
    x = np.tile(np.arange(n), (words, 1))
    out = np.full(words, -1)
    live = np.arange(words)
    for step in range(1, cap * n + 1):
        x = t[x, rng.integers(r, size=(live.size, 1))]
        done = (x == x[:, :1]).all(axis=1)
        if done.any():
            out[live[done]] = step
            x, live = x[~done], live[~done]
            if live.size == 0:
                break
        if step % 50 == 0:
            # keep one column for every state that occurs, repeating the last one
            x.sort(axis=1)
            new = np.ones(x.shape, bool)
            new[:, 1:] = x[:, 1:] != x[:, :-1]
            k = new.sum(axis=1).max()
            order = np.argsort(~new, axis=1, kind="stable")[:, :k]
            x = np.take_along_axis(x, order, axis=1)
    return out


def limit(s):
    """P(Z > s) for the limit law Z."""
    return sum((-1) ** j * (2 * j - 1) * np.exp(-j * (j - 1) * s / 2) for j in range(2, 60))


def main():
    tables = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    words = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    rng = np.random.default_rng(SEED)
    print("r   n   mean of tau/n for each table (words per table: %d)" % words)
    for r, n in ((2, 50), (2, 100), (2, 200), (2, 400), (3, 100), (3, 400)):
        means, unfinished = [], 0
        for _ in range(tables):
            v = times(table(n, r, rng), words, rng)
            unfinished += int((v < 0).sum())
            means.append(v[v > 0].mean() / n if (v > 0).any() else float("inf"))
        print(r, n, " ".join("%.2f" % m for m in means),
              "| median %.2f" % np.median(means), "| unfinished runs %d" % unfinished)
    v = times(table(400, 2, rng), 2000, rng) / 400
    print("one table, r=2, n=400, 2000 words: mean %.3f, unfinished %d" % (v[v > 0].mean(), (v < 0).sum()))
    print("s, share of words with tau > s n, limit")
    for s in np.arange(0.25, 6.01, 0.25):
        print("%.2f %.3f %.3f" % (s, ((v > s) | (v < 0)).mean(), limit(s)))


if __name__ == "__main__":
    main()
