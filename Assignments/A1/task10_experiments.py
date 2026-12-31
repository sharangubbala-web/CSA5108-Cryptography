import numpy as np, random, itertools, time, json, re, glob
A=ord('a')
def clean(s): return re.sub('[^A-Z]','',s.upper())
def arr(s): return np.frombuffer(s.encode(),np.uint8).astype(np.int64)-65
def st(a): return (np.asarray(a)%26+65).astype(np.uint8).tobytes().decode()

NOTES="""
The patient was admitted to the ward on Monday with a fever and a persistent cough that had lasted for nine days. Blood pressure was slightly raised and the pulse was regular. She has a history of diabetes and takes metformin twice daily with food. The chest examination revealed crackles at the right base and an urgent radiograph was requested. Oxygen saturation improved after treatment was started. The nurse recorded the temperature every four hours and informed the doctor when it rose again during the night. Antibiotics were prescribed for seven days and the family was told to watch for breathlessness.
A man of sixty two years attended the clinic for review of hypertension. He reported occasional dizziness when standing and admitted that he often forgets the evening tablet. His weight has increased since the last visit and his cholesterol remains high. The doctor advised a lower salt diet, regular walking and a follow up appointment after six weeks. Kidney function and fasting glucose will be repeated before that date.
The child was brought by her mother with ear pain and poor appetite. There was no rash and the neck was supple. The left ear drum appeared red and swollen. Paracetamol was given for comfort and the parents were asked to return if the pain continued for more than two days or if the child became unusually sleepy.
An elderly woman with chronic lung disease was seen at home. She uses her inhaler incorrectly, so the technique was demonstrated again and written instructions were left with her daughter. Vaccination against influenza was offered and accepted. The community team will visit each month.
The labourer presented with a deep cut on the left forearm after an accident at work. The wound was cleaned, closed with five stitches and covered with a sterile dressing. A tetanus booster was administered. Sutures should be removed in ten days at the nearest clinic and any redness or discharge must be reported at once.
A pregnant patient in the second trimester came for a routine antenatal check. Fetal movements were felt, haemoglobin was low and iron supplements were started. The next scan has been booked at the district hospital and the records will be shared with the midwife.
"""
T=clean(NOTES)
ref="".join(open(f).read() for f in glob.glob('/usr/share/common-licenses/*'))
try:
    from pydoc_data.topics import topics; ref+=" ".join(topics.values())
except ImportError: pass
R=arr(clean(ref))
def ngram(n):
    idx=sum(R[i:len(R)-n+1+i]*26**(n-1-i) for i in range(n))
    c=np.bincount(idx,minlength=26**n)+0.01
    return np.log10(c/c.sum())
UNI=np.bincount(R,minlength=26)/len(R); BI=ngram(2); TRI=ngram(3); QUAD=ngram(4)
def score(x,tab,n):
    if len(x)<n: return 0
    idx=sum(x[i:len(x)-n+1+i]*26**(n-1-i) for i in range(n))
    return tab[idx].sum()

K=np.array([[6,24,1],[13,16,10],[20,17,15]]); Ki=np.array([[8,5,10],[21,8,21],[21,12,8]])
def vig(p,key,s=1):
    k=arr(key); return (p+s*np.resize(k,len(p)))%26
def hill(p,M):
    p=np.concatenate([p,[23]*((-len(p))%3)]).astype(np.int64)
    return (p.reshape(-1,3)@M.T%26).ravel()
def order(key): return sorted(range(len(key)),key=lambda i:key[i])
def col_idx(L,o): n=len(o); return np.concatenate([np.arange(c,L,n) for c in o])
def col_enc(p,o): return p[col_idx(len(p),o)]
def col_dec(c,o):
    x=np.empty_like(c); x[col_idx(len(c),o)]=c; return x
NUR=order("NURSE")

def chi_shift(col):
    cnt=np.bincount(col,minlength=26); n=len(col)
    obs=np.array([np.roll(cnt,-s) for s in range(26)])
    return (((obs-n*UNI)**2)/(n*UNI)).sum(1)
def ioc(x):
    c=np.bincount(x,minlength=26); n=len(x); return (c*(c-1)).sum()/(n*(n-1))

def atk_vig(c):
    cands=[]
    for m in range(1,11):
        k=[int(chi_shift(c[i::m]).argmin()) for i in range(m)]
        p=(c-np.resize(k,len(c)))%26
        # penalise longer keys so that multiples of the true length do not overfit
        cands.append((score(p,TRI,3)-m*np.log10(26),m,p))
    return max(cands,key=lambda t:t[0])[2]

ROWS=np.array(list(itertools.product(range(26),repeat=3)))
def atk_hill(c,top=12,ret=False):
    B=c.reshape(-1,3); out=ROWS@B.T%26; n=len(B)
    lf=np.log10(UNI+1e-6); s=lf[out].sum(1)
    best=np.argsort(s)[::-1][:top]
    res=None
    for trip in itertools.permutations(best,3):
        p=out[list(trip)].T.ravel(); v=score(p,TRI,3)
        if res is None or v>res[0]: res=(v,p)
    return res if ret else res[1]

def atk_col(c,maxn=8):
    res=None; L=len(c)
    for n in range(2,maxn+1):
        perms=np.array(list(itertools.permutations(range(n))))
        X=np.empty((len(perms),L),np.int64)
        for j,o in enumerate(perms): X[j,col_idx(L,o)]=c
        v=np.zeros(len(perms))
        v=TRI[X[:,:-2]*676+X[:,1:-1]*26+X[:,2:]].sum(1)
        j=v.argmax()
        if res is None or v[j]>res[0]: res=(v[j],X[j].copy())
    return res[1]

def atk_mono(c,restarts=6,iters=5000):
    c=np.asarray(c); best=None
    freq=np.argsort(np.bincount(c,minlength=26))[::-1]; ef=np.argsort(UNI)[::-1]
    base=np.empty(26,np.int64); base[freq]=ef
    tab,n=QUAD,4
    for r in range(restarts):
        k=base.copy()
        if r: 
            for _ in range(8):
                i,j=random.sample(range(26),2); k[i],k[j]=k[j],k[i]
        cur=score(k[c],tab,n); stale=0
        for _ in range(iters):
            i,j=random.sample(range(26),2); k[i],k[j]=k[j],k[i]
            v=score(k[c],tab,n)
            if v>cur: cur=v; stale=0
            else: k[i],k[j]=k[j],k[i]; stale+=1
            if stale>1200: break
        if best is None or cur>best[0]: best=(cur,k.copy())
    return best[1][c]

def mono_key(): 
    k=list(range(26)); random.shuffle(k); return np.array(k)

def main():
    random.seed(5108); np.random.seed(5108)
    out={'textlen':len(T),'reflen':len(R)}
    P=arr(T[:600]); S=mono_key()
    C={'Plaintext':P,'Monoalphabetic':S[P],'Vigenere':vig(P,"HEALTH"),'Hill':hill(P,K),'Columnar':col_enc(P,NUR),
       'Layered':col_enc(hill(P,K),NUR)}
    assert (hill(hill(P,K),Ki)==P).all() and (col_dec(col_enc(P,NUR),NUR)==P).all()
    out['ioc']={n:float(ioc(x)) for n,x in C.items()}
    out['hist']={n:(np.bincount(x,minlength=26)/len(x)*100).tolist() for n,x in C.items()}
    out['chi']={n:float(((np.bincount(x,minlength=26)-len(x)*UNI)**2/(len(x)*UNI)).sum()) for n,x in C.items()}
    print(out['textlen'],out['ioc'],flush=True)
    # success rates
    lens=[30,60,120,300,600]; TR=20; A_=arr(T); succ={}; full={}
    starts={L:[random.randrange(0,len(T)-L) for _ in range(TR)] for L in lens}
    for name in ['Monoalphabetic','Vigenere','Hill','Columnar']:
        succ[name]=[]; full[name]=[]
        for L in lens:
            r=[]
            for s in starts[L]:
                p=A_[s:s+L]
                if name=='Monoalphabetic': g=atk_mono(mono_key()[p])
                elif name=='Vigenere': g=atk_vig(vig(p,"HEALTH"))
                elif name=='Hill': g=atk_hill(hill(p,K))[:L]
                else: g=atk_col(col_enc(p,NUR))
                r.append(float((g==p).mean()*100))
            succ[name].append(float(np.mean(r))); full[name].append(sum(x>=99 for x in r))
            print(name,L,succ[name][-1],full[name][-1],flush=True)
    out['succ']=succ; out['full']=full; out['lens']=lens; out['trials']=TR
    # timing
    sizes=[100,1000,10000,100000]; o=NUR; tm={}
    Sl=list(st(S)); key="HEALTH"
    funcs={
     'Monoalphabetic':(lambda s,t:s.translate(t[0]), lambda s,t:s.translate(t[1])),
    }
    sk=st(S); enc_t=str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ",sk); dec_t=str.maketrans(sk,"ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    def v_py(s,sg):
        k=[ord(x)-65 for x in key]
        return "".join(chr((ord(ch)-65+sg*k[i%6])%26+65) for i,ch in enumerate(s))
    def h_py(s,M):
        s+='X'*((-len(s))%3); o_=[]
        for i in range(0,len(s),3):
            a,b,c=ord(s[i])-65,ord(s[i+1])-65,ord(s[i+2])-65
            for r in M: o_.append(chr((r[0]*a+r[1]*b+r[2]*c)%26+65))
        return "".join(o_)
    def t_e(s): return "".join(s[c::5] for c in o)
    def t_d(c):
        x=[None]*len(c); pos=0
        for col in o:
            m=len(range(col,len(c),5)); x[col::5]=c[pos:pos+m]; pos+=m
        return "".join(x)
    M=K.tolist(); Mi=Ki.tolist()
    F={'Monoalphabetic':(lambda s:s.translate(enc_t),lambda s:s.translate(dec_t)),
       'Vigenere':(lambda s:v_py(s,1),lambda s:v_py(s,-1)),
       'Hill':(lambda s:h_py(s,M),lambda s:h_py(s,Mi)),
       'Columnar':(t_e,t_d),
       'Layered':(lambda s:t_e(h_py(s,M)),lambda s:h_py(t_d(s),Mi))}
    for n,(e,d) in F.items():
        tm[n]=[]
        for L in sizes:
            s=(T*(L//len(T)+1))[:L]; c=e(s); assert d(c)[:L]==s
            row=[]
            for f,x in ((e,s),(d,c)):
                reps=[]
                for _ in range(7):
                    N=max(1,20000//L); a=time.perf_counter()
                    for _ in range(N): f(x)
                    reps.append((time.perf_counter()-a)/N*1000)
                row.append(float(np.median(reps)))
            tm[n].append(row)
    out['time']=tm; out['sizes']=sizes
    # layered attacks
    c=C['Layered']
    lay={'Vigenere attack':atk_vig(c),'Columnar attack':atk_col(c),'Hill row attack':atk_hill(c),'Substitution attack':atk_mono(c)}
    out['layfail']={n:float((g[:600]==P).mean()*100) for n,g in lay.items()}
    a=time.perf_counter(); best=None; cnt=0
    for n in range(2,6):
        for od in itertools.permutations(range(n)):
            v,p=atk_hill(col_dec(c,od),top=12,ret=True); cnt+=1
            if best is None or v>best[0]: best=(v,p,od)
    out['joint']={'orders':cnt,'sec':time.perf_counter()-a,'rec':float((best[1][:600]==P).mean()*100)}
    json.dump(out,open('res.json','w'))
    print(json.dumps({k:out[k] for k in ['ioc','chi','time','layfail','joint']}))
main()
