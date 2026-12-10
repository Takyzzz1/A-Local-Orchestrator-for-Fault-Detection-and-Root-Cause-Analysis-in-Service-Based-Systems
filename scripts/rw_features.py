"""Label-blind walk features over a fixed, cutoff-scoped DKG."""
from collections import defaultdict

import numpy as np
from scipy import sparse


ALPHAS = (.15,.30,.55,.75,.90,.95)


def relation_edges(n,edges,bidirectional=True):
    if n < 1:
        raise ValueError("Empty node catalog")
    call=sorted({(int(u),int(v)) for u,v in edges})
    if any(min(u,v)<0 or max(u,v)>=n for u,v in call):
        raise ValueError("Edge outside the catalog")
    return [(u,v,"call") for u,v in call]+([(v,u,"called_by") for u,v in call] if bidirectional else [])


def walks(n,edges,steps,draws,seed,*,p=.5,q=2.,bidirectional=True,restart=True):
    if min(steps,draws,p,q)<=0:
        raise ValueError("Invalid walk parameter")
    adjacency=defaultdict(list)
    touched=defaultdict(set)
    for u,v,relation in relation_edges(n,edges,bidirectional):
        adjacency[u].append((v,relation))
        touched[u].add(v)
        touched[v].add(u)
    rng=np.random.default_rng(seed)
    transition={}
    for start in range(n):
        for _ in range(draws):
            path=[start]
            labels=[]
            previous=None
            for _ in range(steps):
                at=path[-1]
                choices=adjacency[at]
                if not choices:
                    if not restart:
                        break
                    path.append(start)
                    labels.append("restart")
                    previous=None
                    continue
                if previous is None:
                    pick=int(rng.integers(len(choices)))
                else:
                    key=previous,at
                    if key not in transition:
                        w=np.cumsum([1/p if v==previous else 1 if v in touched[previous] else 1/q for v,_ in choices])
                        transition[key]=w/w[-1]
                    pick=int(np.searchsorted(transition[key],rng.random(),side="right"))
                v,relation=choices[pick]
                path.append(v)
                labels.append(relation)
                previous=at
            yield path,labels


def tokens(n,edges,z=None):
    call=relation_edges(n,edges,False)
    incoming=np.bincount([v for _,v,_ in call],minlength=n)
    outgoing=np.bincount([u for u,_,_ in call],minlength=n)
    structure=4*np.digitize(incoming,[1,2,4])+np.digitize(outgoing,[1,2,4])
    if z is None:
        return structure,16
    telemetry=np.asarray(z,dtype=float)
    if telemetry.shape!=(n,):
        raise ValueError("Mismatched telemetry and catalog")
    return 4*structure+np.digitize(np.nan_to_num(telemetry,nan=0),[.5,1.,3.]),64


def contexts(n,edges,k,seed,*,z=None,steps=12,draws=48,bidirectional=True,restart=True):
    if k<1 or steps<k:
        raise ValueError("Context radius exceeds the walk")
    node_tokens,width=tokens(n,edges,z)
    offsets=tuple(range(-k,0))+tuple(range(1,k+1))
    counts=np.zeros((n,width*len(offsets)),dtype=float)
    for path,_ in walks(n,edges,steps,draws,seed,bidirectional=bidirectional,restart=restart):
        a=np.asarray(path)
        for i,o in enumerate(offsets):
            if abs(o)>=len(a):
                continue
            src,dst=(a[-o:],a[:o]) if o<0 else (a[:-o],a[o:])
            np.add.at(counts,(src,width*i+node_tokens[dst]),1.)
    scale=counts.sum(axis=1,keepdims=True)
    return np.sqrt(np.divide(counts,scale,out=np.zeros_like(counts),where=scale>0))


def transition(n,edges,reverse_weight=None):
    if reverse_weight is not None and reverse_weight<=0:
        raise ValueError("Reverse weight must be positive")
    typed=relation_edges(n,edges,reverse_weight is not None)
    row=[u for u,_,_ in typed]
    col=[v for _,v,_ in typed]
    weights=[1. if rel=="call" else reverse_weight for _,_,rel in typed]
    mat=sparse.csr_matrix((weights,(row,col)),shape=(n,n),dtype=float)
    sums=np.asarray(mat.sum(axis=1)).ravel()
    scale=np.divide(1.,sums,out=np.zeros(n),where=sums>0)
    return sparse.diags(scale)@mat,sums==0


def rwpe(n,edges,steps=16):
    if steps<1:
        raise ValueError("RWPE depth must be positive")
    outputs=[]
    for weight in (None,1.):
        matrix,_=transition(n,edges,weight)
        power=sparse.eye(n,format="csr")
        cols=[]
        for _ in range(steps):
            power=power@matrix
            cols.append(power.diagonal())
        outputs.append(np.column_stack(cols))
    return np.column_stack(outputs)


def ppr(n,edges,alpha,reverse_weight=.2,max_steps=300,tol=1e-10):
    """Row i is PPR restarted at candidate i; alpha is continuation probability."""
    if not 0<=alpha<1:
        raise ValueError("Invalid continuation probability")
    matrix,dangling=transition(n,edges,reverse_weight)
    restart=np.eye(n)
    values=restart.copy()
    for _ in range(max_steps):
        missing=values[:,dangling].sum(axis=1)
        following=alpha*(matrix.T@values.T).T+(1-alpha+alpha*missing)[:,None]*restart
        if np.max(np.abs(following-values).sum(axis=1))<tol:
            return following
        values=following
    return values
