"""CSA5108 Tasks 7-9. Run: python3 crypto_lab.py   (needs numpy and Pillow). All randomness is seeded."""
import collections, io, itertools, math, platform, pydoc_data.topics, random, re, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MONO_KEY = "".join(random.Random(2026).sample(A, 26))
VIG_KEY = "HEALTH"
HILL_K = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]])
HILL_KI = np.array([[8, 5, 10], [21, 8, 21], [21, 12, 8]])
COL_KEY = "NURSE"

# ---------- reversible text encoding: any character below code 416 -> A-Z
def encode(text):
    out = []
    for ch in text:
        if ch == "Q": out.append("QQ")
        elif ch in A: out.append(ch)
        else:
            n = ord(ch)
            if n >= 416: raise ValueError("unsupported character")
            out.append("Q" + A[n // 26] + A[n % 26])
    return "".join(out)

def decode(s):
    out, i = [], 0
    while i < len(s):
        if s[i] != "Q": out.append(s[i]); i += 1
        elif s[i + 1] == "Q": out.append("Q"); i += 2
        else: out.append(chr(A.index(s[i + 1]) * 26 + A.index(s[i + 2]))); i += 3
    return "".join(out)

# ---------- ciphers (input and output A-Z)
def mono_enc(p): return p.translate(str.maketrans(A, MONO_KEY))
def mono_dec(c): return c.translate(str.maketrans(MONO_KEY, A))
def vig(p, key, sign=1):
    return "".join(A[(A.index(c) + sign * A.index(key[i % len(key)])) % 26] for i, c in enumerate(p))
def vig_enc(p): return vig(p, VIG_KEY)
def vig_dec(c): return vig(c, VIG_KEY, -1)
def hill_blocks(s, m):
    v = np.array([A.index(c) for c in s]).reshape(-1, 3)
    return "".join(A[x] for x in ((v @ m.T) % 26).ravel())
def hill_enc(p):
    k = 3 - len(p) % 3                      # always pad 1-3 letters; letter value = pad length
    return hill_blocks(p + A[k] * k, HILL_K)
def hill_dec(c):
    p = hill_blocks(c, HILL_KI)
    return p[:-A.index(p[-1])]
def order(key): return sorted(range(len(key)), key=lambda i: (key[i], i))
def col_enc(p, o=None):
    o = o or order(COL_KEY); return "".join(p[i::len(o)] for i in o)
def col_dec(c, o=None):
    o = o or order(COL_KEY); m, out, q = len(o), [""] * len(c), 0
    for k in o:
        n = len(range(k, len(c), m)); out[k::m] = c[q:q + n]; q += n
    return "".join(out)
def prod_enc(p): return col_enc(mono_enc(p))
def prod_dec(c): return mono_dec(col_dec(c))
SCHEMES = {"Monoalphabetic": (mono_enc, mono_dec), "Vigenere": (vig_enc, vig_dec), "Hill": (hill_enc, hill_dec),
           "Columnar": (col_enc, col_dec), "Product": (prod_enc, prod_dec)}

# ---------- language statistics (reference text ships with Python)
CORPUS = re.sub("[^A-Z]", "", " ".join(pydoc_data.topics.topics.values()).upper())[:600000]
FREQ = [CORPUS.count(c) / len(CORPUS) for c in A]
def ngram(k):
    c = collections.Counter(CORPUS[i:i + k] for i in range(len(CORPUS) - k + 1)); t = sum(c.values()); floor = math.log(.01 / t)
    lp = {g: math.log(v / t) for g, v in c.items()}
    return lambda s: sum(lp.get(s[i:i + k], floor) for i in range(len(s) - k + 1))
TRI = ngram(3)
def ioc(items):
    n = len(items); return sum(v * (v - 1) for v in collections.Counter(items).values()) / (n * (n - 1))
def accuracy(a, b): return 100 * sum(x == y for x, y in zip(a, b)) / len(b)

# ---------- cryptanalysis
def break_mono(c, restarts=6, seed=1):
    rng, s = random.Random(seed), c[:3000]
    co = "".join(sorted(A, key=lambda x: -s.count(x))); en = "".join(sorted(A, key=lambda x: -FREQ[A.index(x)]))
    best = None
    for r in range(restarts):
        d = dict(zip(co, en))
        for _ in range(8 if r else 0):
            a, b = rng.sample(A, 2); d[a], d[b] = d[b], d[a]
        score = TRI("".join(d[x] for x in s)); better = True
        while better:
            better = False
            for a, b in itertools.combinations(A, 2):
                d[a], d[b] = d[b], d[a]; new = TRI("".join(d[x] for x in s))
                if new > score: score, better = new, True
                else: d[a], d[b] = d[b], d[a]
        if not best or score > best[0]: best = (score, d)
    return "".join(best[1][x] for x in c)
def break_vig(c):
    s = c[:5000]; I = {m: np.mean([ioc(s[j::m]) for j in range(m)]) for m in range(1, 13)}
    m = min(k for k in I if I[k] > 0.9 * max(I.values()))
    def chi(t): return sum((t.count(x) - f * len(t)) ** 2 / (f * len(t)) for x, f in zip(A, FREQ))
    key = "".join(A[min(range(26), key=lambda k: chi(vig(s[j::m], A[k], -1)))] for j in range(m))
    return vig(c, key, -1)
def inverse26(M):
    d = int(round(np.linalg.det(M)))
    if math.gcd(d % 26, 26) != 1: return None
    adj = np.rint(np.linalg.det(M) * np.linalg.inv(M)).astype(int)
    return (pow(d % 26, -1, 26) * adj) % 26
def break_hill_kpa(c, known):
    """Known-plaintext attack: 'known' is the start of the plaintext."""
    blocks = range(len(known) // 3)
    for t in itertools.combinations(blocks, 3):
        P = np.array([[A.index(x) for x in known[3 * i:3 * i + 3]] for i in t]).T
        Pi = inverse26(P)
        if Pi is None: continue
        C = np.array([[A.index(x) for x in c[3 * i:3 * i + 3]] for i in t]).T
        Ki = inverse26(C @ Pi % 26)
        if Ki is not None: return hill_blocks(c, Ki)
    return ""
ORDERS = [list(k) for m in range(2, 9) for k in itertools.permutations(range(m))]
def break_col(c):
    n = len(c)
    def head(o):   # decrypt only the first rows: enough to score
        m, cols, q = len(o), [None] * len(o), 0
        for k in o:
            L = len(range(k, n, m)); cols[k] = c[q:q + min(L, 40)]; q += L
        return "".join("".join(r) for r in zip(*cols))
    return col_dec(c, max(ORDERS, key=lambda o: TRI(head(o)) / (len(head(o)) - 2)))
def break_product(c):
    """1) find the column order whose output has the most repetitive digrams (unaffected by substitution); 2) solve the substitution."""
    n = len(c)
    def score(o):
        m, cols, q = len(o), [None] * len(o), 0
        for k in o:
            L = len(range(k, n, m)); cols[k] = c[q:q + min(L, 3000 // m)]; q += L
        s = "".join("".join(r) for r in zip(*cols))
        return ioc([s[i:i + 2] for i in range(len(s) - 1)])
    top = sorted(ORDERS, key=score, reverse=True)[:6]
    cands = [break_mono(col_dec(c, o), restarts=3) for o in top]
    return max(cands, key=lambda s: TRI(s[:3000]))

# ---------- test data
def make_text(n, seed=7):
    r = random.Random(seed); out = []; size = 0
    T = ["Patient ID PT-{a} reports fever and dry cough for {d} days.", "Blood pressure was {b}/{e}, within the expected range for age.",
         "The doctor advised rest, plenty of fluids and a review next week.", "Prescription: Amoxicillin {f}00 mg, thrice daily for {d} days.",
         "Laboratory results show haemoglobin of {g}.{d} g/dL.", "No known drug allergy was noted at the time of admission.",
         "Specialist opinion is requested because symptoms have not improved.", "Chest examination shows a mild wheeze on the right side.",
         "Kidney function should be checked again after one month.", "He complains of severe headache and occasional dizziness.",
         "The wound is clean and healing well without any sign of infection.", "Billing: consultation fee Rs. {h} paid at the front desk."]
    while size < n * 1.5 + 200:
        s = r.choice(T).format(a=r.randint(10000, 99999), b=r.randint(100, 150), e=r.randint(60, 95), d=r.randint(2, 9),
                               f=r.randint(2, 5), g=r.randint(8, 15), h=r.randint(200, 999)) + " "
        out.append(s); size += len(s)
    return "".join(out)
RAW = make_text(100000)
LETTERS = re.sub("[^A-Z]", "", make_text(160000).upper())[:100000]

# ---------- steganography: LSB in background pixels only (region of non-interest)
def scan():
    im = Image.new("L", (512, 512), 8); d = ImageDraw.Draw(im)
    d.ellipse((90, 40, 422, 472), fill=190); d.ellipse((114, 68, 398, 444), fill=90)
    d.ellipse((160, 140, 244, 320), fill=40); d.ellipse((268, 140, 352, 320), fill=40); d.ellipse((300, 220, 320, 240), fill=105)
    a = np.array(im.filter(ImageFilter.GaussianBlur(1))).astype(float)
    return np.clip(a + np.random.default_rng(3).normal(0, 3, a.shape), 0, 255).astype(np.uint8)
def slots(img):   # depends only on the upper 7 bits, so it is the same before and after embedding
    idx = np.flatnonzero((img.ravel() >> 1) < 16)
    return np.random.default_rng(99).permutation(idx)       # keyed scatter
def embed(img, msg):
    data = len(msg).to_bytes(4, "big") + msg
    bits = np.unpackbits(np.frombuffer(data, np.uint8)); s = slots(img)
    if len(bits) > len(s): raise ValueError("message too long")
    out = img.ravel().copy(); out[s[:len(bits)]] = (out[s[:len(bits)]] & 254) | bits
    return out.reshape(img.shape)
def extract(img):
    f = img.ravel()[slots(img)]
    n = int.from_bytes(np.packbits(f[:32] & 1).tobytes(), "big")
    if n > (len(f) - 32) // 8: return None
    return np.packbits(f[32:32 + 8 * n] & 1).tobytes()
def psnr(a, b):
    mse = np.mean((a.astype(float) - b) ** 2); return 10 * math.log10(255 ** 2 / mse) if mse else float("inf")
def chi_p(values):   # pairs-of-values test; Wilson-Hilferty approximation of the chi-square tail
    h = np.bincount(values, minlength=256).astype(float); o = h[0::2]; e = (h[0::2] + h[1::2]) / 2; m = e >= 5
    x = ((o[m] - e[m]) ** 2 / e[m]).sum(); k = m.sum() - 1
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k)); return 0.5 * math.erfc(z / math.sqrt(2))

def main():
    print("Python", platform.python_version(), "| numpy", np.__version__, "| mono key", MONO_KEY)
    print("\n== A. Correctness: decrypt(encrypt(m)) == m ==")
    cases = {"patient id": "PT-20481", "punctuation": "Dose: 500 mg, twice/day (after food)!", "mixed case and Q": "Quick qID Q7\nline two\t.",
             "empty": "", "one char": "A", "two chars": "AB", "three chars": "ABC", "four chars": "ABCD", "ends with X": "BOXX",
             "len 1000": RAW[:1000], "len 100000": RAW[:100000]}
    passed = total = 0
    for name, (e, d) in SCHEMES.items():
        for cname, m in cases.items():
            total += 1; ok = decode(d(e(encode(m)))) == m; passed += ok
            if not ok: print("FAIL", name, cname)
    rng = random.Random(5); alpha = "".join(map(chr, range(32, 127))) + "\n\t"
    for i in range(500):
        m = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 80)))
        for e, d in SCHEMES.values():
            total += 1; passed += decode(d(e(encode(m)))) == m
    print(f"{passed}/{total} passed ({len(cases)} named cases and 500 random strings, 5 schemes)")

    print("\n== B. Timing, identical letter plaintexts (ms: encrypt / decrypt) ==")
    for n in (100, 1000, 10000, 100000):
        p = LETTERS[:n]
        for name, (e, d) in SCHEMES.items():
            t = time.perf_counter(); c = e(p); t1 = time.perf_counter(); q = d(c); t2 = time.perf_counter()
            assert q == p
            print(f"{n:>6} {name:<15}{(t1 - t) * 1000:9.3f}{(t2 - t1) * 1000:9.3f}")

    print("\n== C. Cryptanalysis: % of plaintext letters recovered (seconds) ==")
    for n in (100, 1000, 10000, 100000):
        p = LETTERS[:n]
        attacks = {"Monoalphabetic": lambda c: break_mono(c), "Vigenere": break_vig,
                   "Hill (KPA, 30 known)": lambda c: break_hill_kpa(c, p[:30]), "Columnar": break_col,
                   "Product, mono attack": lambda c: break_mono(c), "Product, two-stage": break_product}
        for name, f in attacks.items():
            key = "Product" if name.startswith("Product") else name.split(" ")[0]
            c = SCHEMES[key][0](p); t = time.perf_counter(); q = f(c)
            print(f"{n:>6} {name:<22}{accuracy(q, p):6.1f}  ({time.perf_counter() - t:.1f}s)")

    print("\n== D. Frequency and structure evidence (1000 letters) ==")
    p = LETTERS[:1000]
    for name, c in (("Plain", p), ("Substitution", mono_enc(p)), ("Transposition", col_enc(p)), ("Product", prod_enc(p))):
        top = sorted(collections.Counter(c).values(), reverse=True)[:5]
        print(f"{name:<14} IoC {ioc(c):.4f}  digram IoC {ioc([c[i:i+2] for i in range(len(c)-1)]):.4f}  top counts {top}  top letter {collections.Counter(c).most_common(1)[0][0]}")
    q = p[:500] + A[(A.index(p[500]) + 1) % 26] + p[501:]
    for name, (e, _) in SCHEMES.items():
        print(f"one-letter change -> {sum(a != b for a, b in zip(e(p), e(q)))} ciphertext letter(s) differ: {name}")

    print("\n== E. Steganography ==")
    img = scan(); report = "Report PT-20481: right lower lobe opacity. Review in one week."
    secret = prod_enc(encode(report)).encode(); st = embed(img, secret)
    Image.fromarray(img).save("cover.png"); Image.fromarray(st).save("stego.png")
    got = extract(np.array(Image.open("stego.png")))
    print("encrypt-then-embed round trip:", decode(prod_dec(got.decode())) == report, "| report chars", len(report), "payload bytes", len(secret))
    s = slots(img); print("capacity bytes (background only):", (len(s) - 32) // 8, "| whole image:", img.size // 8)
    body = img >= 32; ch = img != st
    print(f"PSNR {psnr(img, st):.2f} dB | changed pixels {ch.sum()} | max change {np.abs(img.astype(int)-st).max()} | changed diagnostic pixels {(ch & body).sum()}")
    big = embed(img, random.Random(1).randbytes((len(s) - 32) // 8))
    print(f"full background: PSNR {psnr(img, big):.2f} dB, changed diagnostic pixels {((img != big) & body).sum()}")
    wh = img.ravel().copy(); wh[:] = (wh & 254) | np.random.default_rng(4).integers(0, 2, wh.size); wh = wh.reshape(img.shape)
    print(f"whole-image LSB for comparison: PSNR {psnr(img, wh):.2f} dB, changed diagnostic pixels {((img != wh) & body).sum()}")
    for name, x in (("cover", img), ("short report", st), ("full background", big)):
        print(f"chi-square p on background, {name}: {chi_p(x.ravel()[s]):.4f}")
    def survives(x): return extract(x) == secret
    b = io.BytesIO(); Image.fromarray(st).save(b, "PNG"); print("PNG lossless:", survives(np.array(Image.open(b))))
    for q_ in (95, 75):
        b = io.BytesIO(); Image.fromarray(st).save(b, "JPEG", quality=q_); print(f"JPEG {q_}:", survives(np.array(Image.open(b))))
    print("brightness +1:", survives(np.clip(st.astype(int) + 1, 0, 255).astype(np.uint8)))
    print("crop 8 pixels:", survives(st[8:, 8:]))

if __name__ == "__main__":
    main()
