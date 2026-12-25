import sys, numpy as np, ctypes
sys.path.insert(0,'/deeplink/songyzhang/spatialrt/verifier')
from common import AscendSession, lf_render
libm=ctypes.CDLL("libm.so.6"); fmaf=libm.fmaf; fmaf.argtypes=[ctypes.c_float]*3; fmaf.restype=ctypes.c_float
S=160; P=1
prad=np.zeros((P,6,S,S),np.float32); ppos=np.zeros((P,3),np.float32); prgb=np.zeros((P,6,S,S,3),np.uint8); cams=np.zeros((1,6),np.float32)
sess=AscendSession(so_path='/tmp/probe5/out/libspatialrt_ascend910b.so')
out=sess.empty((1,16,64,4),np.float16); d_ppos=sess.buf(ppos); d_prgb=sess.buf(prgb); d_prad=sess.buf(prad); d_cams=sess.buf(cams)
rng=np.random.default_rng(4242)
# Build x values across exponents and signs, both parities, and boundaries
xs=[]
for e in range(-20,20):
    base=np.float32(2.0**e)
    bits=np.array([base],np.float32).view(np.uint32)[0]
    for d in [-2,-1,0,1,2,3]:
        b=np.uint32(int(bits)+d)
        v=b.view(np.float32)
        if np.isfinite(v): xs.append(v); xs.append(-v)
# add near 1, big, small
for scale in [1e-6,1.0,1e3,1e6,1e20]:
    v=np.array([scale],np.float32)[0]; b=np.array([scale],np.float32).view(np.uint32)[0]
    for k in range(-2,4):
        f=np.uint32(int(b)+k).view(np.float32); xs.extend([f,-f])
xs=np.array(xs,np.float32)
tot=0; bad=[]; N=0
def run_batch(a,b,c,label):
    global tot,bad,N
    a=np.asarray(a,np.float32).reshape(-1); b=np.asarray(b,np.float32).reshape(-1); c=np.asarray(c,np.float32).reshape(-1)
    n=len(a); assert n<=256 and len(b)==n and len(c)==n
    if n<256:
        pad=np.ones(256-n,np.float32)
        a=np.concatenate([a,pad]); b=np.concatenate([b,pad]); c=np.concatenate([c,pad])
    flat=prad.reshape(-1); flat[0:256]=a; flat[256:512]=b; flat[512:768]=c
    d_prad.copy_from_numpy(prad)
    lf_render(sess,probes_pos=d_ppos,probes_rgb=d_prgb,probes_rad=d_prad,poses=None,cams=d_cams,out=out,V=0,T=0,L=0,W=64,H=16,P=P,S=S,N_cams=1,mode=1)
    sess.rt.synchronize(); x=np.frombuffer(out.to_numpy((1,16,64,4),np.float16).tobytes(),dtype=np.float32)
    ref=np.array([fmaf(float(a[i]),float(b[i]),float(c[i])) for i in range(256)],np.float32)
    idx=np.where(x[:256].view(np.uint32)!=ref.view(np.uint32))[0]
    tot+=len(idx); N+=256
    if len(idx) and len(bad)<10:
        for i in idx[:2]: bad.append((label,int(i),float(a[i]),float(b[i]),float(c[i]),hex(x[i].view(np.uint32)),hex(ref[i].view(np.uint32)),float(x[i]),float(ref[i])))
# ties with a=1, b=x, c=half gap above x
for sign in [1,-1]:
    xv=(sign*xs).astype(np.float32)
    yv=np.nextafter(xv, np.float32(np.inf) if sign>0 else np.float32(-np.inf))
    cv=((yv.astype(np.float64)-xv.astype(np.float64))*0.5).astype(np.float32)
    for i in range(0,len(xv),256):
        run_batch(np.ones(len(xv[i:i+256]),np.float32), xv[i:i+256], cv[i:i+256], f'tie_up_s{sign}')
# also tie between x and next toward zero using a=-1? For negative/positive both direction
for sign in [1,-1]:
    xv=(sign*xs).astype(np.float32)
    yv=np.nextafter(xv, np.float32(0))
    cv=((yv.astype(np.float64)-xv.astype(np.float64))*0.5).astype(np.float32)
    for i in range(0,len(xv),256):
        run_batch(np.ones(len(xv[i:i+256]),np.float32), xv[i:i+256], cv[i:i+256], f'tie_tz_s{sign}')
# ties with product nontrivial: pick a small integer / dyadic b so a*b exact = x, then c=half-gap offset? Instead a=dyadic, b=x/a exact if power-of-2 a
for e in [-3,-1,0,1,2,3]:
    a=np.full(min(256,len(xs)), 2.0**e, np.float32)
    xv=xs[:len(a)].astype(np.float32)
    b=(xv.astype(np.float64)/(2.0**e)).astype(np.float32)
    # check a*b==x exact; then c tie gap
    prod=np.float32(a*b)
    yv=np.nextafter(prod,np.float32(np.inf))
    cv=((yv.astype(np.float64)-prod.astype(np.float64))*0.5).astype(np.float32)
    run_batch(a,b,cv,f'tie_pow2prod_e{e}')
# Random scalar-like moderate ties: a*b close x via b=1+ulp
for it in range(200):
    a=rng.uniform(-100,100,256).astype(np.float32)
    b=rng.choice([1.0,1.0+2**-12,1.0+2**-23,3.0,5.0],256).astype(np.float32)
    p=(a.astype(np.float64)*b.astype(np.float64)).astype(np.float32)
    # nearest halfway around p with small perturbation
    y=np.nextafter(p,np.float32(np.inf))
    cand=((p.astype(np.float64)+y.astype(np.float64))*0.5 - a.astype(np.float64)*b.astype(np.float64)).astype(np.float32)
    run_batch(a,b,cand,'prod_tie_try')
# tiny c with b=320 all a dense grid
a=np.linspace(-1,1,256).astype(np.float32)
for cc in [7.0e-15,-7.0e-15,1.4e-45,-1.4e-45,0.0]:
    run_batch(a,np.full(256,320.0,np.float32),np.full(256,cc,np.float32),f'tiny_c_{cc}')
print('tie stress diffs',tot,'/',N)
for z in bad: print(z)
