"""Symmetric weak-form cubature in local Cartesian velocities, on finite orbital cells."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from scipy import sparse
from .phase_space import PI

CH=('initial','ejection','exchange','selfcap','evaporation','internal')
MET=('events','center','outer','cut','binding','Ecenter','Eouter','Ecut','j2','Jcenter','Jouter','Jcut',
     'bathN','bathMechanical','positiveOut','positiveHitsCenter','D_to_W','W_to_D','E_D_to_W','E_W_to_D',
     'inDeep','outDeep','deepIncidence','weakIncidence','deepBindingChange','weakBindingChange')
LOOK=np.array([[-1,0,-1],[1,2,3],[-1,4,5]],dtype=int)

def scattering_batches(grid,level,seed=3041,chunk=15,symmetric=True):
    m=grid.m;count=2**level;engine=qmc.Sobol(9,scramble=True,seed=seed);bs=2**min(level,chunk)
    for _ in range(count//bs):
        u=engine.random(bs);r=m.win_low+(m.win_high-m.win_low)*u[:,0]
        v=ndtri(u[:,1:4]);w=ndtri(u[:,4:7])
        g=np.linalg.norm(v-w,axis=1)
        c=2*u[:,7]-1;s=np.sqrt(1-c*c);ang=2*PI*u[:,8]
        d=(g/2)[:,None]*np.stack([s*np.cos(ang),s*np.sin(ang),c],axis=1)
        center=(v+w)/2;v3,v4=center+d,center-d
        a,b,c1,d1=[grid.classify(r,vel) for vel in (v,w,v3,v4)]
        pref=4*PI*r*r*(m.win_high-m.win_low)*np.exp(2*m.psi(r))*g/(2*count*(2 if symmetric else 1))
        def side(a,b,v,w):
            ids=np.stack((a[0],b[0]),axis=1);e=np.stack((a[1],b[1]),axis=1)
            j=np.stack((a[2],b[2]),axis=1)
            if m.name=='C':hit=(e<=0)&(j<2*m.inner*(1-m.inner*e))&(np.stack((v[:,2],w[:,2]),axis=1)<0)
            else:hit=np.zeros_like(e,dtype=bool)
            return ids,e,j,hit
        left=side(a,b,v,w);right=side(c1,d1,v3,v4)
        yield r,left,right,pref
        if symmetric:yield r,right,left,pref

def selected(grid,r,ini,end,weight):
    n=grid.n;ii,ei,ji,fi=ini;oo,eo,jo,fo=end
    ni=(ei>0).sum(axis=1);no=(eo>0).sum(axis=1);ch=LOOK[ni,no]
    good=(ch>=0)&np.all(ii<=n,axis=1)
    a,b=np.minimum(ii[:,0],ii[:,1]),np.maximum(ii[:,0],ii[:,1])
    col=np.where(ni==0,0,np.where(ni==1,1+a,1+n+b*(b+1)//2+a))
    return (r[good],tuple(arr[good] for arr in ini),tuple(arr[good] for arr in end),
            weight[good],ch[good],col[good])
def metrics(grid,ini,end):
    n=grid.n;ii,ei,ji,_=ini;oo,eo,jo,fh=end
    rb=oo<n;eb=eo>0;bi=ei>0
    de=np.maximum(eo,0).sum(1)-np.maximum(ei,0).sum(1)
    dj=(jo*eb).sum(1)-(ji*bi).sum(1)
    groups=[oo==n+i for i in (1,2,3)]
    indeep=((ei>1)&(ii<n)).sum(1);outdeep=((eo>1)&rb).sum(1)
    inweak=(ii<n).sum(1)-indeep;outweak=rb.sum(1)-outdeep
    free=~eb
    values=[np.ones(len(ii)),*[g.sum(1) for g in groups],de,*[(eo*g).sum(1) for g in groups],dj,
            *[(jo*g).sum(1) for g in groups],free.sum(1)-(~bi).sum(1),
            np.maximum(-eo,0).sum(1)-np.maximum(-ei,0).sum(1),free.sum(1),fh.sum(1),
            indeep*outweak/2,inweak*outdeep/2,indeep*(eo*((eo<=1)&rb)).sum(1)/2,
            inweak*(eo*((eo>1)&rb)).sum(1)/2,indeep,outdeep,indeep,inweak,
            (eo*((eo>1)&rb)).sum(1)-(ei*(ei>1)).sum(1),
            (eo*((eo<=1)&rb)).sum(1)-(ei*((ei>0)&(ei<=1))).sum(1)]
    return values

class Kernel:
    def __init__(self,grid,level=20,seed=3041,symmetric=True):
        self.grid=grid;n=grid.n;nc=1+n+n*(n+1)//2;block=n+len(MET)
        shape=(6*block,nc)
        full=sparse.csr_matrix(shape)
        # Accumulating sorted sparse blocks limits memory. Nonoverlapping parent pairs never occur.
        for r,ini,end,weight in scattering_batches(grid,level,seed,symmetric=symmetric):
            r,ini,end,ww,ch,col=selected(grid,r,ini,end,weight)
            rr=[];cc=[];vv=[];offset=ch*block
            for side,sign in [(ini,-1),(end,1)]:
                for tag in side[0].T:
                    keep=tag<n
                    rr.append(offset[keep]+tag[keep]);cc.append(col[keep]);vv.append(sign*ww[keep])
            for i,val in enumerate(metrics(grid,ini,end)):
                keep=val!=0
                rr.append(offset[keep]+n+i);cc.append(col[keep]);vv.append(ww[keep]*val[keep])
            part=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=shape).tocsr()
            full+=part
        self._from_matrix(full)
    def _from_matrix(self,full):
        n=self.grid.n;block=n+len(MET)
        self.columns=np.unique(full.indices)
        full=full[:,self.columns].tocsr();self.ops=[];self.diags=[]
        for k in range(6):
            self.ops.append(full[k*block:k*block+n].tocsr())
            self.diags.append(full[k*block+n:(k+1)*block].tocsr())
        cols=self.columns;pair=cols>=n+1
        q=cols[pair]-n-1;b=((np.sqrt(8*q+1)-1)/2).astype(int)
        self.left=q-b*(b+1)//2;self.right=b
        self.lin=(cols>0)&~pair;self.lin_ids=cols[self.lin]-1;self.pair=pair
        self.constant=cols==0;self.nc=len(cols)
    def monomials(self,h):
        z=np.empty(self.nc);z[self.constant]=1;z[self.lin]=h[self.lin_ids]
        z[self.pair]=h[self.left]*h[self.right]
        return z
    def channel_rates(self,h):
        z=self.monomials(h)
        return np.array([d@z for d in self.diags])
    def system(self,inds):
        n=self.grid.n;H=self.grid.H
        op=sum((self.ops[k] for k in inds),start=sparse.csr_matrix((n,self.nc)))
        op=op.multiply((1/H)[:,None]).tocsr()
        rates=sum((self.diags[k].getrow(0) for k in inds),start=sparse.csr_matrix((1,self.nc))).toarray().ravel()
        lin=np.zeros(n);lin[self.lin_ids]=rates[self.lin]/H[self.lin_ids]
        quadratic=np.zeros((n,n));l,r=self.left,self.right;w=rates[self.pair]
        np.add.at(quadratic,(l,r),w/H[l]);np.add.at(quadratic,(r,l),w/H[r])
        return op,lin,quadratic
