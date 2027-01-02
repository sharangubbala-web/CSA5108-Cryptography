import numpy as np, random, math, re, itertools, glob, io, collections, sysconfig
from PIL import Image, ImageDraw, ImageFilter
from scipy.stats import chi2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng=random.Random(7); A='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
clean=lambda s:re.sub('[^A-Z]','',s.upper())
# corpus for language statistics
files=glob.glob('/usr/share/common-licenses/*')+glob.glob(sysconfig.get_paths()['stdlib']+'/pydoc_data/topics.py')
corp=clean(' '.join(open(f,errors='ignore').read() for f in files))[:900000]
S=["The patient reports fever and dry cough for three days.","Blood pressure was recorded and remains within the normal range.","She has a history of diabetes and takes medicine every morning.","Chest examination shows mild wheeze on the right side.","The doctor advised rest, plenty of fluids and a review next week.","Laboratory results show a low haemoglobin level.","He complains of severe headache and occasional dizziness.","No known drug allergy was noted at the time of admission.","Specialist opinion is requested because symptoms have not improved.","The wound is clean and healing well without any sign of infection.","An X ray of the chest was sent to the central hospital.","Kidney function should be checked again after one month."]
note=''
while len(clean(note))<10000: note+=rng.choice(S)+' '
note="PATIENT ID DIAGNOSIS PRESCRIPTION "+note
P=clean(note)[:10000]
def caesar(p,k): return ''.join(A[(A.index(c)+k)%26] for c in p)
def mono(p,key): return p.translate(str.maketrans(A,key))
def vig(p,k,s=1): return ''.join(A[(A.index(c)+s*A.index(k[i%len(k)]))%26] for i,c in enumerate(p))
def col(p,key):
    n=len(key); return ''.join(p[c::n] for c in key)
def uncol(c,key):
    n=len(key); L=len(c); out=['']*L; pos=0
    for k in key:
        ln=len(range(k,L,n)); out[k::n]=c[pos:pos+ln]; pos+=ln
    return ''.join(out)
freq=np.array([corp.count(c) for c in A])/len(corp)
def chis(t):
    o=np.array([t.count(c) for c in A]); e=freq*len(t); return ((o-e)**2/e).sum()
def ioc(t):
    n=len(t); return sum(v*(v-1) for v in collections.Counter(t).values())/(n*(n-1))
def lm(n):
    c=collections.Counter(corp[i:i+n] for i in range(len(corp)-n+1)); T=sum(c.values()); fl=math.log(.01/T)
    return lambda t:sum(math.log(c[t[i:i+n]]/T) if t[i:i+n] in c else fl for i in range(len(t)-n+1))
tri=lm(3)
acc=lambda a,b:100*sum(x==y for x,y in zip(a,b))/len(b)
# Caesar
for L in (200,10000):
    c=caesar(P[:L],11); k=min(range(26),key=lambda k:chis(caesar(c,-k))); print('caesar',L,k,c[:30])
# Vigenere
key='HEALTH'
for L in (200,1000,10000):
    c=vig(P[:L],key)
    d=collections.Counter()
    seen={}
    for i in range(L-3):
        g=c[i:i+4]
        if g in seen:
            for m in range(2,13):
                if (i-seen[g])%m==0:d[m]+=1
        seen[g]=i
    I={m:np.mean([ioc(c[j::m]) for j in range(m)]) for m in range(1,13)}
    good=[m for m in I if I[m]>0.9*max(I.values())]; m=min(good)
    rec=''.join(A[min(range(26),key=lambda k:chis(caesar(c[j::m],-k)))] for j in range(m))
    print('vig',L,'ioc_c',round(ioc(c),4),'kasiski',d.most_common(5),'I',{k:round(float(v),4) for k,v in I.items()},'m',m,rec,c[:30])
print('ioc plain',ioc(P),'corpus',ioc(corp[:100000]))
# Mono hill climb
mk=list(A); rng.shuffle(mk); mk=''.join(mk)
for L in (200,1000,3000):
    c=mono(P[:L],mk); best=None
    order=''.join(sorted(A,key=lambda x:-c.count(x))); eng=''.join(sorted(A,key=lambda x:-freq[A.index(x)]))
    for r in range(8):
        dk=dict(zip(order,eng))
        if r: 
            for _ in range(8):
                a,b=rng.sample(A,2); dk[a],dk[b]=dk[b],dk[a]
        sc=tri(''.join(dk[x] for x in c)); imp=True
        while imp:
            imp=False
            for a,b in itertools.combinations(A,2):
                dk[a],dk[b]=dk[b],dk[a]; s=tri(''.join(dk[x] for x in c))
                if s>sc: sc=s; imp=True
                else: dk[a],dk[b]=dk[b],dk[a]
        if not best or sc>best[0]: best=(sc,''.join(dk[x] for x in c))
    print('mono',L,acc(best[1],P[:L]),best[1][:60],mk)
# columnar
ck=[3,0,5,2,6,1,4]
for L in (200,1000):
    c=col(P[:L],ck); best=max(((tri(uncol(c,k)),n,k) for n in range(2,8) for k in itertools.permutations(range(n))))
    print('col',L,best[1],best[2],acc(uncol(c,list(best[2])),P[:L]),c[:30])
print('spaces',math.factorial(26),math.log2(math.factorial(26)),math.factorial(7),26**6,math.log2(26**6))
# Hill
B=A+'0123456789'; K=np.array([[3,10,20],[20,9,17],[9,4,17]])
def det3(M): 
    M=[[int(x) for x in r] for r in M]; a,b,c=M[0];d,e,f=M[1];g,h,i=M[2]
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
def adj(M):
    M=[[int(x) for x in r] for r in M]
    return np.array([[((-1)**(i+j))*(lambda m:m[0][0]*m[1][1]-m[0][1]*m[1][0])([[M[r][s] for s in range(3) if s!=i] for r in range(3) if r!=j]) for j in range(3)] for i in range(3)])
while math.gcd(det3(K)%36,36)!=1: K=np.array([[rng.randrange(36) for j in range(3)] for i in range(3)])
def inv(M): d=det3(M)%36; return (pow(d,-1,36)*adj(M))%36
Ki=inv(K)
def hill(t,M):
    v=[B.index(c) for c in t]; return ''.join(B[x] for i in range(0,len(v),3) for x in M.dot(v[i:i+3])%36)
print('K',K.tolist(),'det',det3(K),det3(K)%36,pow(det3(K)%36,-1,36),'adj',(adj(K)%36).tolist(),'inv',Ki.tolist(),(K.dot(Ki)%36).tolist())
for t in ('PT20481XX','AMOX500MG'): c=hill(t,K); print('hill',t,[B.index(x) for x in t],c,hill(c,Ki))
kp='PATIENTIDPT20481DIAGNOSISPRESCRIPTIONAMOX500MG'
kp=kp[:len(kp)//3*3]; bl=[kp[i:i+3] for i in range(0,len(kp),3)]
for tr in itertools.combinations(bl,3):
    Pm=np.array([[B.index(c) for c in b] for b in tr]).T
    if math.gcd(det3(Pm)%36,36)==1:
        Cm=np.array([[B.index(c) for c in hill(b,K)] for b in tr]).T
        R=Cm.dot(inv(Pm))%36
        print('KPA',tr,[hill(b,K) for b in tr],'P',Pm.tolist(),'det',det3(Pm)%36,'Pinv',inv(Pm).tolist(),'C',Cm.tolist(),'R',R.tolist(),(R==K).all());break
g3=7*6*4; 
def gl(p): return (p**3-1)*(p**3-p)*(p**3-p**2)
print('GL36',gl(2)*2**9*gl(3)*3**9)
# lab table
tests=['HB','WBC','GLUC','UREA','CREA','NA','K','CL','CHOL','TSH','ALT']
rows=[f"PT{20480+i:05d}|{tests[i%11]:<4}|{rng.randrange(10,999):03d}" for i in range(1,23)]
T=''.join(r.replace('|','').replace(' ','_') for r in rows); w=len(T)//22
c=col(T,ck); j=57; new='9' if c[j]!='9' else '1'
d=uncol(c[:j]+new+c[j+1:],ck); diff=[i for i in range(len(T)) if d[i]!=T[i]]
print('lab w',w,len(T),rows[:4],'changed',diff,T[diff[0]//w*w:][:w],d[diff[0]//w*w:][:w])
R=[T[i:i+w] for i in range(0,len(T),w)]; sw=R[:]; sw[2],sw[12]=sw[12],sw[2]; T2=''.join(sw)
chk=lambda s:sum(map(ord,s))%997
wk=lambda s:sum(((i%10)+1)*ord(x) for i,x in enumerate(s))%997
pw=lambda s:sum((i+1)*ord(x) for i,x in enumerate(s))%997
print('swap simple',chk(T),chk(T2),'periodic',wk(T),wk(T2),'positional',pw(T),pw(T2),R[2],R[12])
# images
g=np.random.default_rng(3)
im=Image.new('L',(256,256),8); dr=ImageDraw.Draw(im)
dr.ellipse((45,20,211,236),fill=190); dr.ellipse((57,34,199,222),fill=90)
dr.ellipse((80,70,122,160),fill=40); dr.ellipse((134,70,176,160),fill=40); dr.ellipse((112,165,144,195),fill=150); dr.ellipse((150,110,164,124),fill=230)
a=np.array(im.filter(ImageFilter.GaussianBlur(1))).astype(int)
a=np.clip(a+g.normal(0,3,a.shape),0,255).astype(np.uint8)
def ent(x):
    p=np.bincount(x.ravel(),minlength=256)/x.size; p=p[p>0]; return -(p*np.log2(p)).sum()
def corr(x): return np.corrcoef(x[:,:-1].ravel(),x[:,1:].ravel())[0,1]
sh=((a.astype(int)+97)%256).astype(np.uint8); perm=np.random.default_rng(2026).permutation(a.size); pm=a.ravel()[perm].reshape(a.shape)
back=np.empty(a.size,np.uint8); back[perm]=pm.ravel()
print('dec ok',(((sh.astype(int)-97)%256)==a).all(),(back.reshape(a.shape)==a).all())
for n,x in (('orig',a),('shift',sh),('perm',pm)): print(n,ent(x),corr(x.astype(float)))
fig,ax=plt.subplots(2,3,figsize=(7,4.6))
for i,(n,x) in enumerate((('Original',a),('Intensity shift (+97)',sh),('Pixel permutation',pm))):
    ax[0,i].imshow(x,cmap='gray',vmin=0,vmax=255); ax[0,i].set_title(n,fontsize=9); ax[0,i].axis('off')
    ax[1,i].hist(x.ravel(),bins=256,range=(0,256)); ax[1,i].tick_params(labelsize=6); ax[1,i].set_yscale('log')
plt.tight_layout(); plt.savefig('f1.png',dpi=200); plt.close()
# LSB
msg=b"REPORT PT-20481: Chest X-ray shows right lower lobe opacity. Suggest AMOX 500MG thrice daily for 5 days. Review in one week."
bits=np.unpackbits(np.frombuffer(msg,np.uint8))
def emb(b):
    f=a.ravel().copy(); f[:len(b)]=(f[:len(b)]&254)|b; return f.reshape(a.shape)
st=emb(bits); ext=lambda x:np.packbits(x.ravel()[:len(bits)]&1).tobytes()
def psnr(x,y): return 10*math.log10(255**2/np.mean((x.astype(float)-y)**2))
def pov(x):
    h=np.bincount(x.ravel(),minlength=256).astype(float); o=h[0::2]; e=(h[0::2]+h[1::2])/2; m=e>=5
    s=((o[m]-e[m])**2/e[m]).sum(); df=m.sum()-1; return s,df,chi2.sf(s,df)
full=emb(g.integers(0,2,a.size).astype(np.uint8))
print('lsb',len(msg),len(bits),a.size//8,ext(st)==msg,psnr(a,st),psnr(a,full))
for n,x in (('cover',a),('short',st),('full',full)): print('chi',n,pov(x))
for q in (100,95,75):
    bf=io.BytesIO(); Image.fromarray(st).save(bf,'JPEG',quality=q); y=np.array(Image.open(bf))
    print('jpeg',q,np.mean((y.ravel()[:len(bits)]&1)!=bits),ext(y)==msg,psnr(st,y))
Image.fromarray(np.hstack([a,st,((a^st)*255).astype(np.uint8)])).save('f2.png')
cover=("Dear staff, the central hospital will hold a training session on safe record handling next week. All clinic teams should send one nurse and one front desk member to attend. Please carry your identity cards and arrive on time. Lunch will be provided at the venue and travel claims can be submitted to the billing office after the event. Kindly confirm your names with the clinic manager before Friday evening. ")*3
W=cover.split(); secret=b"PT-20481 REVIEW"; sb=''.join(f'{x:08b}' for x in secret)
print('text words',len(W),'cap bits',len(W)-1,'need',len(sb))
s=''.join(w+('  ' if i<len(sb) and sb[i]=='1' else ' ') for i,w in enumerate(W))
gaps=re.findall(r' +',s)[:len(sb)]; o=''.join('1' if len(x)==2 else '0' for x in gaps)
print(bytes(int(o[i:i+8],2) for i in range(0,len(o),8)), 'after reflow double gaps', ' '.join(s.split()).count('  '), len(s)-len(' '.join(s.split())))
print('--extra')
pos=6*w+12; ci=[i for i in range(len(T)) if uncol(''.join('#' if j==i else x for j,x in enumerate(c)),ck)[pos]=='#'][0]
nd='9' if c[ci]!='9' else '1'; d=uncol(c[:ci]+nd+c[ci+1:],ck)
print('cell ct pos',ci,c[ci],nd,R[6],d[6*w:7*w],chk(d),wk(d),pw(d),'orig',chk(T),wk(T),pw(T))
for a1,b1 in ((2,7),):
    q=R[:]; q[a1],q[b1]=q[b1],q[a1]; q=''.join(q); print('swap',R[a1],R[b1],chk(q),wk(q),pw(q))
L=list(T); i=6*w+11
for i in [r*w+11 for r in range(22)]:
    js=[j for j in [r*w+11 for r in range(22)] if j!=i and (j-i)%10==0 and L[j]>='4' and L[i]<='5']
    if js: j=js[0]; break
F=L[:]; F[i]=chr(ord(F[i])+4); F[j]=chr(ord(F[j])-4); F=''.join(F)
print('forge',i//w,R[i//w],F[i//w*w:][:w],j//w,R[j//w],F[j//w*w:][:w],wk(F),pw(F))
for n,x in (('cover',a),('short',st)):
    print('prefix',n,pov(x.ravel()[:len(bits)]))
