"""Tasks 10 and 12. Run in the same folder as crypto_lab.py."""
import time, random, collections, math
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from crypto_lab import *

names = ["Monoalphabetic", "Vigenere", "Hill", "Columnar", "Product"]
p = LETTERS[:10000]
texts = [("Plaintext", p)] + [(n, SCHEMES[n][0](p)) for n in names]
fig, ax = plt.subplots(3, 2, figsize=(7, 7), sharey=True)
for a, (n, t) in zip(ax.ravel(), texts):
    a.bar(list(A), [100 * t.count(x) / len(t) for x in A]); a.set_title(f"{n} (IoC {ioc(t):.4f})", fontsize=9); a.tick_params(labelsize=6)
for a in ax[:, 0]: a.set_ylabel("% of letters", fontsize=8)
plt.tight_layout(); plt.savefig("g1.png", dpi=200); plt.close()
for n, t in texts: print("IOC", n, round(ioc(t), 4))

sizes = [100, 1000, 10000, 100000]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.9))
for i, lab in enumerate(("Encryption", "Decryption")):
    for n, m in zip(names, "os^dx"):
        ys = []
        for s in sizes:
            q = LETTERS[:s]; f = SCHEMES[n][i]; x = SCHEMES[n][0](q) if i else q
            best = 9e9
            for _ in range(5):
                t = time.perf_counter(); f(x); best = min(best, time.perf_counter() - t)
            ys.append(best * 1000)
        ax[i].loglog(sizes, ys, marker=m, label=n, ms=4); print("TIME", lab, n, [round(v, 3) for v in ys])
    ax[i].set_title(lab + " time (ms)", fontsize=9); ax[i].set_xlabel("characters", fontsize=8); ax[i].tick_params(labelsize=7); ax[i].grid(alpha=.3)
ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig("g2.png", dpi=200); plt.close()

lens = [60, 120, 250, 500, 1000]
plt.figure(figsize=(7, 3.2))
for n, m in zip(names, "os^dx"):
    ys = []
    for L in lens:
        vals = []
        for start in (0, 20000, 50000):
            q = LETTERS[start:start + L]; c = SCHEMES[n][0](q)
            r = {"Monoalphabetic": lambda: break_mono(c), "Vigenere": lambda: break_vig(c), "Hill": lambda: break_hill_kpa(c, q[:30]),
                 "Columnar": lambda: break_col(c), "Product": lambda: break_product(c)}[n]()
            vals.append(accuracy(r, q))
        ys.append(float(np.mean(vals)))
    print("SUCC", n, [round(v, 1) for v in ys])
    plt.plot(lens, ys, marker=m, label=n + (" (known plaintext)" if n == "Hill" else ""))
plt.xscale("log"); plt.xticks(lens, lens); plt.xlabel("ciphertext letters"); plt.ylabel("mean % recovered (3 texts)"); plt.legend(fontsize=7); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("g3.png", dpi=200); plt.close()

# ---- Task 12
hdr = "PATIENTIDDIAGNOSIS"
m1 = hdr + "DIABETESMELLITUSTYPETWO"; m2 = "PRESCRIPTIONAMOXICILLINTHRICEDAILY"
c1, c2 = vig(m1, "HEALTH"), vig(m2, "HEALTH")
print("KPA key stream", "".join(A[(A.index(c) - A.index(x)) % 26] for c, x in zip(c1[:12], hdr)), c1[:12])
print("repeated-key: c2 read with key from c1", vig(c2, "HEALTH", -1), c1, c2)

# redesigned scheme: no headers, random padding, per-message Vigenere key (20) + per-message column order (9)
def new_keys(rng): return "".join(rng.choice(A) for _ in range(20)), rng.sample(range(9), 9)
def pad(msg, rng, size=240):
    return A[len(msg) // 26] + A[len(msg) % 26] + msg + "".join(rng.choices(A, weights=FREQ, k=size - 2 - len(msg)))
def new_enc(msg, k, rng): return col_enc(vig(pad(msg, rng), k[0]), k[1])
def new_dec(c, k):
    s = vig(col_dec(c, k[1]), k[0], -1); n = A.index(s[0]) * 26 + A.index(s[1]); return s[2:2 + n]
rng = random.Random(12); ok = 0
for i in range(1000):
    msg = LETTERS[i * 40:i * 40 + rng.randint(1, 200)]; k = new_keys(rng); c = new_enc(msg, k, rng); ok += new_dec(c, k) == msg
print("NEW roundtrip", ok)
res = collections.defaultdict(list)
for i in range(5):
    msg = LETTERS[i * 500:i * 500 + 200]; k = new_keys(rng); c = new_enc(msg, k, rng)
    body = lambda r: accuracy(r[2:202], msg)
    for n, f in (("mono", break_mono), ("vig", break_vig), ("col", break_col), ("product", break_product)):
        res[n].append(body(f(c)))
    k2 = new_keys(rng); res["wrongkey"].append(accuracy((vig(col_dec(c, k2[1]), k2[0], -1))[2:202], msg))
    # same insider, old key from another message
print("NEW attacks", {n: round(float(np.mean(v)), 1) for n, v in res.items()})
H = 20 * math.log2(26) + math.log2(math.factorial(9)); print("H bits", H, 26**20, math.factorial(9), "unicity", H / 3.2)

# old recommendation: Vigenere then columnar, one key reused
def old_enc(m): return col_enc(vig(m, "HEALTH"))
def break_old(c):
    def score(o):
        s = col_dec(c[:], o)[:1200]
        return max(np.mean([ioc(s[j::m]) for j in range(m)]) - 0.0002 * m for m in range(2, 11))
    top = sorted((o for o in ORDERS if len(o) <= 7), key=score, reverse=True)[:5]
    return max((break_vig(col_dec(c, o)) for o in top), key=lambda s: TRI(s[:3000]))
for L in (250, 500, 1000):
    q = LETTERS[:L]; t = time.perf_counter(); r = break_old(old_enc(q)); print("OLD", L, round(accuracy(r, q), 1), round(time.perf_counter() - t, 1))

# stronger attacker: told the key length, padding layout and column order; climbs the 20-letter key with trigrams
def climb(c, order_):
    s = col_dec(c, order_); best = (-9e9, "")
    r = random.Random(3)
    for restart in range(12):
        key = [r.choice(A) for _ in range(20)]
        cur = TRI(vig(s, "".join(key), -1)); better = True
        while better:
            better = False
            for i in range(20):
                for x in A:
                    old = key[i]; key[i] = x; v = TRI(vig(s, "".join(key), -1))
                    if v > cur: cur, better = v, True
                    else: key[i] = old
        if cur > best[0]: best = (cur, vig(s, "".join(key), -1))
    return best[1]
rng = random.Random(21); vals = []; t = time.perf_counter()
for i in range(5):
    msg = LETTERS[3000 + i * 500:3200 + i * 500]; k = new_keys(rng); c = new_enc(msg, k, rng)
    vals.append(accuracy(climb(c, k[1])[2:202], msg))
print("CLIMB", [round(v, 1) for v in vals], "sec per order", (time.perf_counter() - t) / 5)
