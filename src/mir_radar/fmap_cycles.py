"""Alternating-cycle conditional sampler; adapted from archived miR-RADAR study code.

This is a source-adapted implementation, not the published XSwap package.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def cycle_sampler(initial, mask, pscore, edge_rows, edge_cols, bin_starts, bin_sizes, bin_caps,
                  bin_weights, rngseed, burn, draws, thin, mode):
    """mode 0: all supported k; 1: only k=2; 2: k<=3.
    Prior proposal for k=2 .60, k=3 .25, k=4 .10, k>=5 share .05.
    If upper k<4, redistribute within supported choices. All >=2 have support.
    Proposal includes every failed draw; no state-dependent normalization.
    """
    np.random.seed(rngseed)
    x=initial.copy()
    rr=edge_rows.copy(); cc=edge_cols.copy()
    npos=int(np.sum(initial)); nscore=pscore.shape[0]
    total=np.zeros(nscore,dtype=np.float64)
    for m in range(nscore):
        total[m]=np.sum(pscore[m]*initial)
    out=np.empty((draws,nscore),dtype=np.float64)
    changed=np.zeros(initial.shape,dtype=np.uint8)
    accepted=np.zeros(12,dtype=np.int64)
    proposed=np.zeros(12,dtype=np.int64)
    ids=np.empty(max(2, np.max(bin_caps)),dtype=np.int32)
    oldc=np.empty(max(2, np.max(bin_caps)),dtype=np.int32)
    newc=np.empty(max(2, np.max(bin_caps)),dtype=np.int32)
    total_steps=burn+draws*thin
    for step in range(total_steps):
        pick=np.random.random()*bin_weights[-1]
        b=0
        while b<bin_weights.shape[0]-1 and pick>=bin_weights[b]:
            b+=1
        n=bin_sizes[b]; cap=bin_caps[b]
        if mode==1 and cap>2:
            cap=2
        elif mode==2 and cap>3:
            cap=3
        if cap<2:
            if step>=burn and (step-burn+1)%thin==0:
                out[(step-burn+1)//thin-1]=total/npos
            continue
        # normalized weights over 2..cap; positive for every k in full mode.
        p=np.random.random()
        wsum=0.0
        for j in range(2,cap+1):
            if j==2:wj=.60
            elif j==3:wj=.25
            elif j==4:wj=.10
            else:wj=.05/(cap-4)
            wsum+=wj
        selector=p*wsum
        k=2
        while k<cap:
            if k==2:w=.60
            elif k==3:w=.25
            elif k==4:w=.10
            else:w=.05/(cap-4)
            if selector<w:break
            selector-=w
            k+=1
        proposed[min(k,11)]+=1
        valid=True
        for j in range(k):
            z=np.random.randint(n)
            for t in range(j):
                if ids[t]==z:
                    while True:
                        z=np.random.randint(n)
                        fresh=True
                        for tt in range(j):
                            if ids[tt]==z:
                                fresh=False;break
                        if fresh:break
                    break
            ids[j]=z
            if j>0:
                rnew=rr[bin_starts[b]+z]; cnew=cc[bin_starts[b]+z]
                for t in range(j):
                    if rr[bin_starts[b]+ids[t]]==rnew or cc[bin_starts[b]+ids[t]]==cnew:
                        valid=False
        if valid:
            for j in range(k):
                oldc[j]=cc[bin_starts[b]+ids[j]]
            for j in range(k):
                newc[j]=oldc[(j+1)%k]
                r=rr[bin_starts[b]+ids[j]]
                if not mask[r,newc[j]] or x[r,newc[j]]!=0:
                    valid=False;break
        if valid:
            for j in range(k):
                r=rr[bin_starts[b]+ids[j]]
                x[r,oldc[j]]=0
                changed[r,oldc[j]]=1
            for j in range(k):
                ind=bin_starts[b]+ids[j]
                r=rr[ind]
                x[r,newc[j]]=1
                changed[r,newc[j]]=1
                cc[ind]=newc[j]
                for m in range(nscore):
                    total[m]+=pscore[m,r,newc[j]]-pscore[m,r,oldc[j]]
            accepted[min(k,11)]+=1
        if step>=burn and (step-burn+1)%thin==0:
            out[(step-burn+1)//thin-1]=total/npos
    return out,accepted,proposed,x,cc,changed

