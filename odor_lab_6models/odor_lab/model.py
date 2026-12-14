"""两任务 1D CNN。输入 (样本,通道,60)，输出气体类别与该类别的 ppm。"""
import numpy as np

def forward(m, x):
    w = np.lib.stride_tricks.sliding_window_view((x-m['mean'])/m['scale'], 3, axis=2)
    a = np.einsum('nctk,fck->nft', w, m['W']) + m['b'][None,:,None]
    h = np.maximum(a,0).reshape(len(x),-1,29,2).mean(axis=3).reshape(len(x),-1)
    u = h @ m['H'] + m['d']
    z = np.maximum(u,0)
    logits = z @ m['O'] + m['e']
    k = len(m['classes'])
    ex = np.exp(logits[:,:k]-logits[:,:k].max(axis=1,keepdims=True))
    return ex/ex.sum(axis=1,keepdims=True), logits[:,k:], (w,a,h,u,z)


def infer(m,x):
    prob, reg, _ = forward(m,x)
    ix = prob.argmax(axis=1)
    ppm = reg[np.arange(len(x)),ix]*m['ps'][ix]+m['pm'][ix]
    return ix, prob, ppm


def fit(x, labels, ppm, batches, held):
    classes,y = np.unique(labels,return_inverse=True)
    test = np.asarray(batches)==held
    tr = ~test
    if not test.any() or len(classes)<2:
        raise ValueError('需要至少两类气体，以及一个完整留出批次')
    for i in range(len(classes)):
        if not np.any(test & (y==i)) or len(np.unique(ppm[tr & (y==i)]))<2:
            raise ValueError('每种气体在训练批次至少两个浓度，留出批次须覆盖所有气体')
    rng=np.random.default_rng(42)
    k=len(classes)
    pm=np.array([ppm[tr & (y==i)].mean() for i in range(k)])
    ps=np.array([ppm[tr & (y==i)].std() for i in range(k)])
    target=(ppm-pm[y])/ps[y]
    c=x.shape[1]
    m=dict(classes=classes, mean=x[tr].mean(axis=(0,2),keepdims=True),
           scale=x[tr].std(axis=(0,2),keepdims=True).clip(1e-8),pm=pm,ps=ps,
           W=rng.normal(0,(2/(3*c))**.5,(12,c,3)), b=np.zeros(12),
           H=rng.normal(0,(2/348)**.5,(348,32)),d=np.zeros(32),
           O=rng.normal(0,.12,(32,2*k)),e=np.zeros(2*k))
    first={}; second={}; step=0
    for epoch in range(65):
        order=rng.permutation(np.flatnonzero(tr))
        for start in range(0,len(order),16):
            ids=order[start:start+16]; n=len(ids); rows=np.arange(n)
            p,r,(w,a,h,u,z)=forward(m,x[ids])
            p[rows,y[ids]]-=1
            dr=np.zeros_like(r)
            dr[rows,y[ids]]=np.clip(r[rows,y[ids]]-target[ids],-1,1)
            dy=np.column_stack((p,dr))/n
            du=(dy@m['O'].T)*(u>0)
            dh=(du@m['H'].T).reshape(n,12,29)
            da=np.repeat(dh*.5,2,axis=2)*(a>0)
            grad=dict(O=z.T@dy,e=dy.sum(0),H=h.T@du,d=du.sum(0),
                      W=np.einsum('nft,nctk->fck',da,w),b=da.sum(axis=(0,2)))
            step+=1
            for key,g in grad.items():
                first[key]=.9*first.get(key,0)+.1*g
                second[key]=.999*second.get(key,0)+.001*g*g
                m[key]-=.001*(first[key]/(1-.9**step))/(np.sqrt(second[key]/(1-.999**step))+1e-8)
    ix,_,estimate=infer(m,x[test])
    cm=np.zeros((k,k),int)
    np.add.at(cm,(y[test],ix),1)
    mae=[float(np.mean(np.abs(estimate[y[test]==i]-ppm[test][y[test]==i]))) for i in range(k)]
    return m,cm,mae
