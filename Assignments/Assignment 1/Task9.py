"""CSA5108 Assignment 1. Run: python crypto.py   (needs numpy, pillow)
Letters are enciphered; digits, spaces and punctuation stay in place."""
import io, json, math, random, time, itertools
from collections import Counter
import numpy as np
from PIL import Image

A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
MONO = 'QWERTYUIOPASDFGHJKLZXCVBNM'
VKEY, TKEY = 'HEALTH', 'DOCTOR'
HK, HKI = ((3, 3), (2, 5)), ((15, 17), (20, 9))
FREQ = [.0817,.0149,.0278,.0425,.127,.0223,.0202,.0609,.0697,.0015,.0077,.0403,.0241,
        .0675,.0751,.0193,.001,.0599,.0633,.0906,.0276,.0098,.0236,.0015,.0197,.0007]

def letters(t):
    return ''.join(c.upper() for c in t if c.isascii() and c.isalpha())

def restore(template, stream):
    """Put enciphered letters back into the original layout; append any padding."""
    it, out = iter(stream), []
    for c in template:
        if c.isascii() and c.isalpha():
            x = next(it)
            out.append(x.lower() if c.islower() else x)
        else:
            out.append(c)
    return ''.join(out) + ''.join(it)

# ---------- schemes (act on an A-Z stream) ----------
def caesar(s, d=1, k=3):
    return ''.join(A[(A.index(c) + d*k) % 26] for c in s)
def mono(s, d=1):
    return s.translate(str.maketrans(A, MONO) if d == 1 else str.maketrans(MONO, A))
def vigenere(s, d=1, key=VKEY):
    return ''.join(A[(A.index(c) + d*A.index(key[i % len(key)])) % 26] for i, c in enumerate(s))
def hill(s, d=1):
    K = HK if d == 1 else HKI
    if len(s) % 2: s += 'X'
    v = [A.index(c) for c in s]
    return ''.join(A[(r[0]*v[i] + r[1]*v[i+1]) % 26] for i in range(0, len(v), 2) for r in K)
def order(key):
    return sorted(range(len(key)), key=lambda i: (key[i], i))
def columnar(s, d=1, key=TKEY):
    m = len(key)
    if d == 1: return ''.join(s[i::m] for i in order(key))
    out, p = [''] * len(s), 0
    for i in order(key):
        n = len(range(i, len(s), m))
        out[i::m] = s[p:p+n]; p += n
    return ''.join(out)

SCHEMES = {'Caesar': caesar, 'Monoalphabetic': mono, 'Vigenere': vigenere,
           'Hill': hill, 'Columnar': columnar}

def encrypt(name, text):
    s = letters(text)
    return restore(text, SCHEMES[name](s, 1)), len(s)
def decrypt(name, cipher, n):
    s = SCHEMES[name](letters(cipher), -1)[:n]        # drop Hill padding
    pad = len(letters(cipher)) - n
    return restore(cipher[:len(cipher)-pad] if pad else cipher, s)

# ---------- cryptanalysis ----------
def chi(s):
    n, c = len(s), Counter(s)
    return sum((c[A[i]] - n*f)**2 / (n*f) for i, f in enumerate(FREQ))
def ioc(s):
    return sum(v*(v-1) for v in Counter(s).values()) / max(1, len(s)*(len(s)-1))
def best_shift(s):
    return min(range(26), key=lambda k: chi(caesar(s, -1, k)))
def break_caesar(c):
    return caesar(c, -1, best_shift(c))
def break_vigenere(c):
    scores = {L: sum(ioc(c[i::L]) for i in range(L))/L for L in range(1, 13)}
    L = next((L for L in scores if scores[L] > 0.065), max(scores, key=scores.get))
    return vigenere(c, -1, ''.join(A[best_shift(c[i::L])] for i in range(L)))
def break_columnar(c, crib='PATIENT'):
    n = len(c)
    for m in range(2, 8):
        for perm in itertools.permutations(range(m)):
            start, p = [0]*m, 0
            for i in perm:
                start[i] = p; p += n//m + (i < n % m)
            if all(c[start[j % m] + j//m] == crib[j] for j in range(len(crib))):
                key = [''] * m
                for rank, i in enumerate(perm): key[i] = A[rank]
                return columnar(c, -1, ''.join(key))
    return ''
def break_mono(c, plain):
    """Known words only: PATIENT, DIAGNOSIS, PRESCRIPTION."""
    table = {}
    for w in ('PATIENT', 'DIAGNOSIS', 'PRESCRIPTION'):
        i = plain.find(w)
        if i >= 0: table.update(zip(c[i:i+len(w)], w))
    return ''.join(table.get(x, '.') for x in c)
def break_hill(c, plain):
    """Known-plaintext attack using two invertible pairs from the first 40 letters."""
    for i, j in itertools.combinations(range(0, min(40, len(plain)-1), 2), 2):
        a, b, d, e = (A.index(x) for x in (plain[i], plain[j], plain[i+1], plain[j+1]))
        det = (a*e - b*d) % 26
        if math.gcd(det, 26) != 1: continue
        inv = pow(det, -1, 26)
        Pi = ((e*inv, -b*inv), (-d*inv, a*inv))
        C = ((A.index(c[i]), A.index(c[j])), (A.index(c[i+1]), A.index(c[j+1])))
        K = [[sum(C[r][t]*Pi[t][s] for t in range(2)) % 26 for s in range(2)] for r in range(2)]
        return K == [list(r) for r in HK]
    return False

# ---------- steganography: LSB outside the diagnostic region ----------
def phantom():
    y, x = np.mgrid[0:256, 0:256]
    img = np.full((256, 256), 12.0)
    body = ((x-128)/100)**2 + ((y-128)/115)**2 < 1
    img[body] = 200
    img[((x-128)/90)**2 + ((y-128)/105)**2 < 1] = 90
    img[(x-165)**2 + (y-105)**2 < 81] = 230
    img += np.random.default_rng(7).normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), body
def embed(img, body, msg):
    data = len(msg.encode()).to_bytes(2, 'big') + msg.encode()
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    idx = np.flatnonzero(~body.ravel())
    if len(bits) > len(idx): raise ValueError('message too long')
    out = img.ravel().copy()
    out[idx[:len(bits)]] = (out[idx[:len(bits)]] & 254) | bits
    return out.reshape(img.shape)
def extract(img, body):
    bits = img.ravel()[np.flatnonzero(~body.ravel())] & 1
    n = int.from_bytes(np.packbits(bits[:16]).tobytes(), 'big')
    return np.packbits(bits[16:16+8*n]).tobytes().decode(errors='replace')

# ---------- tests ----------
SENT = ['PATIENT ID PT-20481. ', 'DIAGNOSIS: type 2 diabetes with early kidney involvement. ',
        'PRESCRIPTION: metformin 500 mg twice daily after meals. ',
        'The patient reports tiredness and increased thirst in the evening. ',
        'Serum creatinine is slightly raised; repeat the blood test in 2 weeks. ',
        'A specialist opinion is requested from the central hospital. ',
        'Advise a low salt diet, regular walking and daily sugar readings. ']
def sample(size):
    rng = random.Random(size)
    t = SENT[0]
    while len(t) < size: t += rng.choice(SENT)
    return t[:size]

def main():
    R = {}
    edge = ['', 'A', 'abc', 'PT-20481', '500 mg, twice; daily!', '12345', 'Zz' * 50 + 'q']
    cases = edge + [sample(n) for n in (100, 101, 1000, 10000, 100000)]
    passed = 0
    for name in SCHEMES:
        for m in cases:
            c, n = encrypt(name, m)
            assert decrypt(name, c, n) == m, (name, m[:30])
            passed += 1
    R['passed'] = passed
    R['time'], R['attack'] = {}, {}
    for size in (100, 1000, 10000, 100000):
        m = sample(size); p = letters(m)
        for name, f in SCHEMES.items():
            t = time.perf_counter(); c = f(p, 1); e = time.perf_counter() - t
            t = time.perf_counter(); d = f(c, -1); dt = time.perf_counter() - t
            assert d[:len(p)] == p
            R['time'].setdefault(name, []).append((e*1000, dt*1000))
            if name == 'Caesar': ok = break_caesar(c) == p
            elif name == 'Vigenere': ok = break_vigenere(c) == p
            elif name == 'Columnar': ok = break_columnar(c) == p
            elif name == 'Hill': ok = break_hill(c, p)
            else:
                g = break_mono(c, p); ok = 100*sum(a == b for a, b in zip(g, p))/len(p)
            R['attack'].setdefault(name, []).append(ok)
    img, body = phantom()
    report = 'Report PT-20481: early nephropathy; renal ultrasound advised.'
    c, n = encrypt('Vigenere', report)
    st = embed(img, body, c)
    got = extract(st, body)
    assert got == c and decrypt('Vigenere', got, n) == report
    diff = np.abs(st.astype(int) - img)
    mse = float(np.mean(diff.astype(float)**2))
    buf = io.BytesIO(); Image.fromarray(st).save(buf, 'JPEG', quality=95)
    R['stego'] = dict(chars=len(report), capacity=int((~body).sum())//8 - 2,
                      psnr=10*math.log10(255**2/mse), changed=int((diff > 0).sum()),
                      maxdiff=int(diff.max()), inside=int(diff[body].sum()),
                      jpeg_ok=extract(np.array(Image.open(buf)), body) == c)
    Image.fromarray(img).save('cover.png'); Image.fromarray(st).save('stego.png')
    json.dump(R, open('results.json', 'w'))
    print(json.dumps(R, indent=1))

if __name__ == '__main__':
    main()
