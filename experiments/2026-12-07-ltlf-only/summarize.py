"""Recompute Table 2-compatible bootstrap SE and paired fusion-minus-only deltas."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'2026-11-16'
paths=json.loads((HERE/'paths.local.json').read_text(encoding='utf-8-sig'))
WORK=Path(paths['work_dir']); AUDIT=Path(paths['audit_dir'])
sys.path.insert(0,str(WORK/'python_packages'))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,matthews_corrcoef
from threadpoolctl import threadpool_limits
threadpool_limits(1)

source=BASE/'scripts/recompute_bootstrap_from_private_predictions.py'
tree=ast.parse(source.read_text(encoding='utf-8'))
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='scorer']
assert len(nodes)==1
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'))
protocol=json.loads((BASE/'statistics/protocol.json').read_text())
protocol.pop('elapsed_sec',None)  # The original suite's runtime is not this run's runtime.
B=protocol['replicates']
PREFIX={'Coveo':'protected_first_v1_seed42','Electronics':'electronics_act_rel_seed42_v1','Cosmetics':'cosmetics_pre_purchase_act_rel_seed42_v1'}
rows=[]; contrasts=[]; checks={}
(HERE/'statistics').mkdir(exist_ok=True)
for dataset,prefix in PREFIX.items():
    d=dataset.lower()
    run=HERE/'private/runs'/d
    pred=pd.read_csv(run/'test_predictions.csv',dtype={'session_id':str})
    fusion=pd.read_csv(AUDIT/'runs'/f'{prefix}_full_ltlf/predictions.csv',dtype={'session_id':str})
    pd.testing.assert_frame_equal(pred[['session_id','label']],fusion[['session_id','label']])
    assert pred.session_id.is_unique and pred.threshold.nunique()==fusion.threshold.nunique()==1
    y=pred.label.to_numpy(np.int64)
    ps=[pred.probability.to_numpy(np.float64),fusion.probability.to_numpy(np.float64)]
    thresholds=[float(pred.threshold.iloc[0]),float(fusion.threshold.iloc[0])]
    if dataset=='Coveo':
        g=np.arange(len(y)); unit='session';cluster_sha=None
    else:
        cp=WORK/f'{d}_bootstrap_clusters.csv'
        cluster=pd.read_csv(cp,dtype=str).set_index('session_id',verify_integrity=True)
        users=cluster.loc[pred.session_id,'user_id']
        assert users.notna().all()
        # Confirm IDs against the source split's user_id, not just map coverage.
        sp=(WORK/'electronics_rebuild/electronics_ready_noleak/electronics_splits/seed_42/test.csv' if dataset=='Electronics'
            else WORK/'cosmetics_pre_purchase_seed42/test.csv')
        src=pd.read_csv(sp,dtype=str,usecols=['session_id_hash','user_id']).set_index('session_id_hash',verify_integrity=True)
        assert np.array_equal(users.to_numpy(),src.loc[pred.session_id,'user_id'].to_numpy())
        g=pd.factorize(users)[0];unit='user';cluster_sha=hashlib.sha256(cp.read_bytes()).hexdigest()
    ng=int(g.max())+1
    setting='neural_all'
    seed=protocol['base_seed']+int(hashlib.sha256((dataset+setting).encode()).hexdigest()[:6],16)
    rng=np.random.default_rng(seed)
    funcs=[scorer(y,p,t) for p,t in zip(ps,thresholds)]
    point=np.array([f(np.ones(len(y),dtype=np.int64)) for f in funcs])
    expected=np.array([[matthews_corrcoef(y,p>=t),average_precision_score(y,p)] for p,t in zip(ps,thresholds)])
    assert np.allclose(point,expected,rtol=0,atol=1e-12)
    values=np.empty((B,2,2))
    for b in range(B):
        w=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        values[b]=[f(w) for f in funcs]
        if b==0:
            direct=np.array([[matthews_corrcoef(y,p>=t,sample_weight=w),average_precision_score(y,p,sample_weight=w)] for p,t in zip(ps,thresholds)])
            assert np.allclose(values[b],direct,rtol=0,atol=1e-12)
    assert np.isfinite(values).all()
    # These are the exact original Table 2 resamples, so compare all fusion replicates.
    frozen=np.load(BASE/f'statistics/{d}_neural_all_replicates.npz')
    j=frozen['names'].tolist().index('full_ltlf')
    assert int(frozen['seed'])==seed
    max_difference=float(np.max(np.abs(values[:,1,:]-frozen['values'][:,j,:])))
    assert max_difference<2e-12,(dataset,max_difference)
    np.savez_compressed(HERE/f'statistics/{d}_replicates.npz',values=values,point=point,
                        names=['ltlf_only_full_history','full_ltlf'],metrics=['MCC','AP'],seed=seed)
    se=values.std(axis=0,ddof=1)
    met=json.loads((run/'metrics.json').read_text())
    row=dict(dataset=dataset,condition='Act+Rel LTLf-only (full history)',status='new_training',n=len(y),positive_n=int(y.sum()),
             MCC=point[0,0],MCC_SE=se[0,0],AP=point[0,1],AP_SE=se[0,1],threshold=thresholds[0],
             best_epoch=met['best_epoch'],actual_epochs_ran=met['actual_epochs_ran'],n_params=met['n_params'],
             bootstrap_unit=unit,n_units=ng,replicates=B,bootstrap_seed=seed)
    rows.append(row)
    delta=point[1]-point[0];dv=values[:,1]-values[:,0]
    for k,metric in enumerate(['MCC','AP']):
        q=np.quantile(dv[:,k],[.025,.975])
        contrasts.append(dict(dataset=dataset,contrast='Short+Full-LTLf minus LTLf-only',metric=metric,
                              estimate=delta[k],bootstrap_SE=float(dv[:,k].std(ddof=1)),
                              lower_95=q[0],upper_95=q[1],bootstrap_unit=unit,n_units=ng,replicates=B,bootstrap_seed=seed))
    checks[dataset]=dict(n=len(y),n_units=ng,seed=seed,cluster_map_sha256=cluster_sha,
                         source_user_ids_equal=True if unit=='user' else None,
                         max_fusion_replicate_difference=max_difference,
                         point_and_weighted_bootstrap_match_sklearn=True)
    print(dataset,json.dumps(row),flush=True)
pd.DataFrame(rows).to_csv(HERE/'results.csv',index=False)
pd.DataFrame(contrasts).to_csv(HERE/'paired_deltas.csv',index=False)
protocol.update(setting='neural_all',checks=checks,scorer_source=str(source),
                scorer_source_lf_sha256=hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                contrast='Short+Full-LTLf minus LTLf-only; shared original Table 2 resamples')
(HERE/'statistics/protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
cells=[]
for row in rows:
    cells.extend([f"\\vse{{{row[m]:.3f}}}{{{row[m+'_SE']:.3f}}}" for m in ['MCC','AP']])
latex='Act+Rel LTLf-only (full history) & '+' & '.join(cells)+r' \\'+'\n'
(HERE/'neural_row.tex').write_text(latex,encoding='utf-8')
print(latex,flush=True)
