"""Unsymmetrized collision-count tests and continuum-versus-projection baselines."""
import numpy as np
from .phase_space import Grid,model,DATA,Q0,F0,K,rule,PI,kepler_times
from .collision_operator import Kernel,scattering_batches,selected
import csv,json
def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def balance():
    rows=[]
    for ne,nj,lvl in [(12,5,16),(12,5,19),(24,9,19),(24,9,21),(32,12,22)]:
        gr=Grid(model('A'),ne,nj)
        pos=np.zeros((6,gr.n));neg=pos.copy()
        for batch in scattering_batches(gr,lvl,92734,symmetric=False):
            r,ini,out,w,ch,_=selected(gr,*batch)
            for side,arr in [(ini,neg),(out,pos)]:
                for ids in side[0].T:
                    keep=ids<gr.n
                    arr+=np.bincount((ch*gr.n+ids)[keep],w[keep],minlength=6*gr.n).reshape(6,-1)
        for name,cc in [('seed_ej',[0,1]),('cap_ev',[3,4]),('exchange',[2]),('internal',[5]),('all',range(6))]:
            ins=pos[cc].sum(0);outs=neg[cc].sum(0);delta=ins-outs
            rows.append(dict(ne=ne,nj=nj,level=lvl,channel=name,L1=sum(abs(delta))/sum(ins+outs),
                          max_cell_absolute=max(abs(delta)),total=sum(delta)))
    save('balance_raw',rows)
def finite_source(gr,r,n=50):
    y=1/r;t,w=rule(n);v=np.sqrt(2*y)*np.cbrt(t) # volume-uniform speed
    x=y-v*v/2;xx=x[:,None];l2=(r*v[:,None])**2*(1-t[None,:]**2)
    T=2*PI*(.5/xx)**1.5
    duty=2*(kepler_times(xx,l2,gr.m.win_high)-kepler_times(xx,l2,gr.m.win_low))/T
    return Q0*4*PI/3*(2*y)**1.5*np.sum(w[:,None]*w[None,:]*duty*(xx>=gr.m.xmin))
def more():
    rows=[];summary={}
    for tag in ('A_coarse','A_main','A_fine','B_coarse','B_main','B_fine','C_coarse','C_main','C_fine'):
        d=np.load(DATA/(tag+'.npz'));m=json.loads(str(d['metadata']))
        grid=Grid(model(m['model']),m['ne'],m['nj'])
        h=d['hs'];H=d['H'];sr=d['dN'][0];exact=d['source']
        integ=sum(abs(sr-exact))/sum(exact)
        # Residence shell mass and direct velocity quadrature use different variables.
        nr=(h[-1]@d['orad'].T)/d['vol'];rr=d['moments'][-1,:,0]
        local_err=np.dot(abs(nr-rr),d['vol'])/np.dot(rr,d['vol'])
        summary[tag]=dict(source_L1=float(integ),source_reference="full isotropic bath on retained orbit space",density_2methods_L1=local_err)
        if m['model'] in ['A','B']:
            for r in ([.62,.85,1.,1.5,2.5,3.6] if m['model']=='A' else [.15,.35,.6,1.,1.6,3.,6.,12.]):
                q=grid.at_r(r,36)[0]
                ref=Q0*4*PI/3*(2/r)**1.5 if m['model']=='A' else finite_source(grid,r,96)
                rows.append(dict(model=tag,R=r,analytic=ref,solution=q@(sr/H),ideal_cells=q@(exact/H)))
        if tag=='A_main':
            # Analytic reduced source/ejection solution, integrated over velocity at r.
            t,w=rule(100);more_rows=[]
            for T in [.1,1.,3.,10.]:
                it=np.argmin(abs(d['times']-T))
                for r in [.6,.9,1.3,2.,3.5]:
                    psi=1/r;x=psi*(1-t**(2/3));meas=4*PI/3*(2*psi)**1.5*w
                    val=np.sum(meas*F0*np.exp(x)*(-np.expm1(-2*K*np.exp(-x)*T)))
                    q=grid.at_r(r,48)[0];obs=q@d['case1'][it]
                    more_rows.append(dict(T=T,R=r,analytic=val,numerical=obs,relative=obs/val-1))
            save('ejection_benchmark',more_rows)
    save('source_benchmark',rows)
    (DATA/'projection_checks.json').write_text(json.dumps(summary,indent=2))
def columns():
    rows=[]
    for name in ('A','B','C'):
        gr=Grid(model(name),16,6).geometry(16);ker=Kernel(gr,19,4991)
        sent=np.zeros(gr.n)
        for i,d in enumerate(ker.diags):
            # Per parent monomial, restored kinetic (incl. off-grid/absorbed daughters) number balance.
            event,center,outer,cut=[d.getrow(j).toarray().ravel() for j in range(4)]
            check=ker.ops[i].sum(axis=0).A.ravel()+center+outer+cut-[1,-1,0,1,-1,0][i]*event
            rows.append(dict(model=name,channel=i,max_column_abs=max(abs(check)),total_flux=event.sum()))
            if i in (1,3):
                sent[ker.lin_ids]+=(1 if i==3 else -1)*event[ker.lin]
        if name!='C':
            # Strong cell target under thermal basis and the finite shell: integrate dwell-weighted gamma.
            t,w=rule(30);u,wu=rule(20);bounds=gr.m
            pred=[]
            for lo,hi in zip(gr.xe[:-1],gr.xe[1:]):
                x=lo+(hi-lo)*t;l,h=bounds.bounds(x)
                for j in range(gr.nj):
                    ll=l[:,None]+(h-l)[:,None]*(j+u)/gr.nj
                    stay=2*(kepler_times(x[:,None],ll,bounds.win_high)-kepler_times(x[:,None],ll,bounds.win_low))
                    val=4*PI**2*np.sum(w[:,None]*wu*(hi-lo)*(h-l)[:,None]/gr.nj*stay*
                                    (F0*np.exp(x)*2*K*(x-1))[:,None])
                    pred.append(val)
            save('target_identity_'+name,[dict(cell=i,x=gr.meanE[i],numeric=v,analytic=q)
                     for i,(v,q) in enumerate(zip(sent,pred))])
    save('column_checks',rows)
def observable_convergence():
    rows=[]
    for name in 'ABC':
        files={tag:np.load(DATA/(name+'_'+tag+'.npz')) for tag in ['coarse','main','fine','seed']}
        for level,other in [('coarse','main'),('main','fine'),('main','seed')]:
            d,ref=files[level],files[other];t=d['times'];n=d['hs']*d['H'];nr=ref['hs']*ref['H']
            for when in [.1,1.,10.,100.]:
                i=np.argmin(abs(t-when));a=d['moments'][i,:,0];b=ref['moments'][i,:,0]
                val=dict(model=name,T=when,level=level,reference=other,mass_rel=n[i].sum()/nr[i].sum()-1,
                         binding_rel=(n[i]@d['meanE'])/(nr[i]@ref['meanE'])-1,
                         density_L1=np.sum(abs(a-b)*d['vol'])/np.sum(b*d['vol']))
                for j,ch in enumerate(d['labels']):val[str(ch)+'_relative']=d['rates'][i,j,0]/ref['rates'][i,j,0]-1
                rows.append(val)
        for ff in files.values():ff.close()
    save('observable_convergence',rows)
if __name__=='__main__':balance();columns();more();observable_convergence()
