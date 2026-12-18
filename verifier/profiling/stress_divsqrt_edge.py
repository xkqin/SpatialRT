import sys, numpy as np
sys.path.insert(0,'/deeplink/songyzhang/spatialrt/verifier')
from common import AscendSession, lf_render
S=160; P=1
prad=np.zeros((P,6,S,S),np.float32); ppos=np.zeros((P,3),np.float32); prgb=np.zeros((P,6,S,S,3),np.uint8); cams=np.zeros((1,6),np.float32)
sess=AscendSession(so_path='/tmp/probe5/out/libspatialrt_ascend910b.so')
out=sess.empty((1,16,64,4),np.float16); d_ppos=sess.buf(ppos); d_prgb=sess.buf(prgb); d_prad=sess.buf(prad); d_cams=sess.buf(cams)
rng=np.random.default_rng(2027)
totd=tots=0; badd=[]; bads=[]
def run(a,b,label):
    global totd,tots
    flat=prad.reshape(-1); flat[0:256]=a; flat[256:512]=b; flat[512:768]=0
    d_prad.copy_from_numpy(prad)
    lf_render(sess,probes_pos=d_ppos,probes_rgb=d_prgb,probes_rad=d_prad,poses=None,cams=d_cams,out=out,V=0,T=0,L=0,W=64,H=16,P=P,S=S,N_cams=1,mode=1)
    sess.rt.synchronize(); x=np.frombuffer(out.to_numpy((1,16,64,4),np.float16).tobytes(),dtype=np.float32)
    refd=(a/b).astype(np.float32); refs=np.sqrt(b).astype(np.float32)
    nd=int((x[256:512].view(np.uint32)!=refd.view(np.uint32)).sum())
    ns=int((x[512:768].view(np.uint32)!=refs.view(np.uint32)).sum())
    totd+=nd; tots+=ns
    if nd and len(badd)<8:
        for i in np.where(x[256:512].view(np.uint32)!=refd.view(np.uint32))[0][:2]:
            badd.append((label,int(i),float(a[i]),float(b[i]),hex(x[256+i].view(np.uint32)),hex(refd[i].view(np.uint32)),float(x[256+i]),float(refd[i])))
    if ns and len(bads)<8:
        for i in np.where(x[512:768].view(np.uint32)!=refs.view(np.uint32))[0][:2]:
            bads.append((label,int(i),float(b[i]),hex(x[512+i].view(np.uint32)),hex(refs[i].view(np.uint32)),float(x[512+i]),float(refs[i])))
# 1) quotient around powers of two q0=2^e, a=RN(q0*b)
for it in range(400):
    e=rng.integers(-20,20,256).astype(np.float64)
    q0=np.exp2(e).astype(np.float32)
    b=(rng.uniform(0.5,2.0,256)*np.exp2(rng.integers(-20,20,256).astype(np.float64))).astype(np.float32)
    a=(q0.astype(np.float64)*b.astype(np.float64)).astype(np.float32)
    run(a,b,'divpow')
# 2) quotient around non-power binades
for it in range(400):
    q0=(rng.uniform(1,2,256)*np.exp2(rng.integers(-20,20,256).astype(np.float64))).astype(np.float32)
    b=(rng.uniform(0.5,2.0,256)*np.exp2(rng.integers(-20,20,256).astype(np.float64))).astype(np.float32)
    a=(q0.astype(np.float64)*b.astype(np.float64)).astype(np.float32)
    run(a,b,'divgen')
# 3) sqrt around powers/nonpowers: b=RN(q0^2)
for it in range(400):
    e=rng.integers(-30,30,256).astype(np.float64)
    q0=np.exp2(e).astype(np.float32)
    b=(q0.astype(np.float64)*q0.astype(np.float64)).astype(np.float32)
    a=np.ones(256,np.float32) # safe divisor 1
    run(a,b,'sqrtpow')
for it in range(400):
    q0=(rng.uniform(1,2,256)*np.exp2(rng.integers(-30,30,256).astype(np.float64))).astype(np.float32)
    b=(q0.astype(np.float64)*q0.astype(np.float64)).astype(np.float32)
    a=np.ones(256,np.float32)
    run(a,b,'sqrtgen')
print('edge div diffs',totd,'sqrt diffs',tots)
print('badd',badd[:4]); print('bads',bads[:4])
