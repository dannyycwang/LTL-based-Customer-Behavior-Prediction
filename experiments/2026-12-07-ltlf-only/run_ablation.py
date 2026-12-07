"""Seed-42 full-history Act+Rel ablation anchored to the 2026-11-16 replay.

Only z reaches model.forward. Original private inputs are opened read-only.
All individual predictions, identifiers and weights go under ignored private/.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '2026-11-16'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paths', type=Path, default=HERE/'paths.local.json')
parser.add_argument('--dataset', choices=['coveo','electronics','cosmetics','all'], default='all')
parser.add_argument('--audit-only', action='store_true')
parser.add_argument('--inference-only', action='store_true')
args = parser.parse_args()
os.environ['LTLF_PATHS'] = str(args.paths.resolve())
paths = json.loads(args.paths.read_text(encoding='utf-8-sig'))
sys.path.insert(0, str(Path(paths['work_dir'])/'python_packages'))
sys.path.insert(0, str(BASE/'replay'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from threadpoolctl import threadpool_limits
from sklearn.metrics import matthews_corrcoef, average_precision_score, f1_score
import run_coveo as coveo
import run_act_rel_seed42 as replay
from diagnose_coveo import sha, vector, freeze
from fix_cosmetics_parser import parse_event_trace

# Windows checkout uses CRLF; preserve the checkout and materialize LF copies.
# Their bytes must still pass the original recorded SHA-256 checks below.
source_dir=HERE/'private/source_lf'
source_dir.mkdir(parents=True,exist_ok=True)
for source in [*(BASE/'models').glob('*.py'),*(BASE/'formulas').glob('*.json')]:
    (source_dir/source.name).write_bytes(source.read_bytes().replace(b'\r\n',b'\n'))
coveo.MODEL_SOURCE=source_dir/'product_rawid_vs_ltl_experiment.py'
coveo.BASE_SOURCE=source_dir/'ltl_integrated_pytorch_behavior_dwell_automaton_experiment.py'
coveo.BASIS=source_dir/'coveo_ranked20.json'
replay.DEFAULT_BASIS=source_dir/'electronics_top10.json'
replay.COSMETICS_BASIS=source_dir/'cosmetics_ranked20.json'
replay.SOURCES={k:source_dir/v.name for k,v in replay.SOURCES.items()}

threadpool_limits(1)
torch.set_num_threads(4)
AUDIT = Path(paths['audit_dir'])
WORK = Path(paths['work_dir'])
PREFIX = {'coveo':'protected_first_v1_seed42', 'electronics':'electronics_act_rel_seed42_v1',
          'cosmetics':'cosmetics_pre_purchase_act_rel_seed42_v1'}
EXPECTED = {'coveo':(38490,7698),'electronics':(21062,4213),'cosmetics':(25836,5140)}

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def checked_hash(path, expected):
    value = sha(Path(path))
    assert value == expected, f'Hash mismatch: {path}: {value} != {expected}'
    return value

def metrics(y, p, t=.5):
    return dict(MCC=float(matthews_corrcoef(y,p>=t)), AP=float(average_precision_score(y,p)),
                F1=float(f1_score(y,p>=t,zero_division=0)))

def prepare(dataset):
    fusion = AUDIT/'runs'/f'{PREFIX[dataset]}_full_ltlf'
    reference = json.loads((BASE/'results/runs'/fusion.name/'config.json').read_text())
    local = json.loads((fusion/'config.json').read_text())
    assert local == reference, 'Private fusion configuration differs from exported Table 2 run'
    evidence = dict(dataset=dataset, reference_run=str(fusion), reference_config_sha256=sha(fusion/'config.json'),
                    reference_config_equal=True, status='new_training', checks={},
                    source_newlines='Private LF copies of CRLF checkout; LF SHA-256 equals original recorded hash')
    if dataset == 'coveo':
        source = Path(paths['coveo_data'])
        checked_hash(source, reference['dataset_sha256'])
        checked_hash(coveo.BASIS, reference['basis_sha256'])
        checked_hash(coveo.MODEL_SOURCE, reference['model_source_sha256'])
        checked_hash(coveo.BASE_SOURCE, reference['evaluator_source_sha256'])
        df = pd.read_csv(source, dtype={'session_id_hash':str}, usecols=['session_id_hash','split','purchase','logic_trace_compact'])
        old = dict(np.load(AUDIT/'reconstructed_split_seed_42.npz'))
        splits, protected = coveo.protected_split(df,42,old)
        basis = json.loads(coveo.BASIS.read_text())[:10]
        assert json.loads((fusion/'basis.json').read_text()) == basis
        trees = [freeze(r['formula_tree']) for r in basis]
        z = np.load(fusion/'features.npy')
        assert z.shape == (len(df),10)
        # Re-evaluate every row: features.npy has no embedded IDs or formula order.
        reconstructed = np.stack([vector([set(s)&set(coveo.PROPS) for s in json.loads(x)],trees)
                                  for x in df.logic_trace_compact])
        assert np.array_equal(z,reconstructed), 'Coveo full-history feature replay differs'
        frames, arrays = {}, {}
        for key, idx in splits.items():
            saved = pd.read_csv(fusion/f'{key}_ids.csv',dtype={'session_id':str})
            checked_hash(fusion/f'{key}_ids.csv',reference['splits'][key])
            frame = pd.DataFrame({'session_id':df.session_id_hash.iloc[idx].to_numpy(),
                                  'label':df.purchase.iloc[idx].to_numpy()})
            pd.testing.assert_frame_equal(saved,frame)
            frames[key] = frame
            arrays[key] = (z[idx].astype(np.float32),frame.label.to_numpy(np.float32))
        base, _ = coveo.load_originals()
        module = base
        evidence.update(feature_path=str(fusion/'features.npy'),feature_sha256=sha(fusion/'features.npy'),
                        split_sha256=reference['splits'],basis_sha256=reference['basis_sha256'],
                        protected_formula_pool_n=int(protected.sum()),all_features_replayed=True,
                        source_sha256=reference['dataset_sha256'])
    else:
        module = replay.original(dataset)
        data = replay.inputs(dataset,'full_ltlf',module,'pre_purchase' if dataset=='cosmetics' else 'historical')
        assert data['split_hashes'] == reference['split_source_sha256']
        assert data['basis_sha256'] == reference['basis_sha256']
        assert data['feature_sha256'] == reference['feature_sha256']
        checked_hash(replay.SOURCES[dataset],reference['source_sha256'])
        basis = data['basis']
        assert json.loads((fusion/'basis.json').read_text()) == basis
        frames, arrays = {}, {}
        for key in replay.SPLITS:
            frame = data['frames'][key][['session_id_hash','purchase','length']].rename(columns={'session_id_hash':'session_id','purchase':'label'})
            saved = pd.read_csv(fusion/f'{key}_ids.csv',dtype={'session_id':str})
            pd.testing.assert_frame_equal(frame,saved)
            ds = data['partitions'][key]
            zz = ds.tensors[data['names'].index('z')].numpy()
            yy = ds.tensors[data['names'].index('y')].numpy()
            arrays[key] = (zz,yy)
            frames[key] = frame
        trees=[freeze(ast.literal_eval(r['formula_tree']) if isinstance(r['formula_tree'],str) else r['formula_tree']) for r in basis]
        # Verify actual full-history semantics on every feature row as well as file hashes.
        if dataset=='electronics':
            from verify_electronics_rebuild import DWELL_ATOMS
            split_dir=WORK/'electronics_rebuild/electronics_ready_noleak/electronics_splits/seed_42'
            traces=[]
            for key in replay.SPLITS:
                df=pd.read_csv(split_dir/f'{key}.csv',usecols=['atom_sequence'])
                traces.extend([[set(s)-DWELL_ATOMS for s in json.loads(x)] for x in df.atom_sequence])
            feature_path=WORK/'electronics_rebuild/seed42_act_rel_features/full_ltlf.npz'
        else:
            traces=[]
            for key in replay.SPLITS:
                df=pd.read_csv(WORK/'cosmetics_pre_purchase_seed42'/f'{key}.csv',usecols=['prop_BP','n_events'])
                tt=[parse_event_trace(x) for x in df.prop_BP]
                assert np.array_equal([len(x) for x in tt],df.n_events.to_numpy())
                traces.extend(tt)
            feature_path=WORK/'cosmetics_pre_purchase_seed42/features/full_ltlf/Z_BP_top10_cosmetics_dec.npz'
        reconstructed=np.stack([vector(t,trees) for t in traces])
        assert np.array_equal(reconstructed,np.concatenate([a[0] for a in arrays.values()]))
        evidence.update(feature_path=str(feature_path),feature_sha256=data['feature_sha256'],
                        split_sha256=data['split_hashes'],basis_sha256=data['basis_sha256'],
                        all_features_replayed=True,source_sha256=reference['source_sha256'])
    all_ids = pd.concat(frames.values()).session_id
    assert all_ids.is_unique
    for z,y in arrays.values():
        assert z.shape==(len(y),10) and np.isin(z,[0,1]).all()
    assert (len(frames['test']),int(frames['test'].label.sum())) == EXPECTED[dataset]
    fp = pd.read_csv(fusion/'predictions.csv',dtype={'session_id':str})
    pd.testing.assert_frame_equal(fp[['session_id','label']],frames['test'][['session_id','label']])
    assert fp.threshold.nunique()==1
    point = metrics(fp.label.to_numpy(),fp.probability.to_numpy(),fp.threshold.iloc[0])
    table = pd.read_csv(BASE/'results/act_rel_seed42_summary/first_purchase_results.csv')
    row = table[(table.dataset.str.lower()==dataset)&(table.condition=='Short+Full-LTLf')].iloc[0]
    assert np.allclose([point['MCC'],point['AP']],[row.MCC,row.AUPRC],atol=1e-12,rtol=0)
    evidence.update(n_by_split={k:len(f) for k,f in frames.items()},
                    positives_by_split={k:int(f.label.sum()) for k,f in frames.items()},
                    fusion_predictions_sha256=sha(fusion/'predictions.csv'),fusion_metrics=point,
                    checks=dict(split_ids_and_labels_exact=True,unique_sessions=True,formula_order_exact=True,
                                full_history_all_rows_exact=True,features_binary_N_by_10=True,
                                fusion_predictions_aligned=True,fusion_metrics_match_Table2=True))
    return module,arrays,frames,basis,reference,evidence

def run(dataset):
    print('AUDIT',dataset,flush=True)
    module,arrays,frames,basis,reference,evidence=prepare(dataset)
    out=HERE/'private/runs'/dataset
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'alignment_audit.json',evidence)
    save_json(HERE/'audit'/f'{dataset}.json',evidence)
    save_json(out/'basis.json',basis)
    print('AUDIT PASSED',dataset,evidence['n_by_split'],flush=True)
    if args.audit_only:return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no silent CPU fallback')
    device=torch.device('cuda')
    (coveo.set_seed if dataset=='coveo' else module.set_seed)(42)
    if dataset=='coveo':
        model=module.MLPBinaryClassifier(input_dim=10,hidden_dim=64,dropout=.1)
        epochs,patience,batch,eval_batch,monitor=25,999,256,256,'F1'
        mode='verification_only / ZDataset / MLPBinaryClassifier'
    elif dataset=='electronics':
        model=module.FusionClassifier(feature_pack='verification_only',z_dim=10,n_products=0,n_categories=0)
        epochs,patience,batch,eval_batch,monitor=20,4,256,256,'AP'
        mode='FusionClassifier(feature_pack=verification_only)'
        assert not model.use_raw and not hasattr(model,'raw_encoder')
    else:
        model=module.CosmeticsPredictor(mode='z_only',z_dim=10)
        epochs,patience,batch,eval_batch,monitor=25,5,512,1024,'MCC'
        mode='CosmeticsPredictor(mode=z_only)'
        assert model.raw_encoder is None
    model=model.to(device)
    loaders={}
    for k,(z,y) in arrays.items():
        ds=module.ZDataset(z,y) if dataset=='coveo' else TensorDataset(torch.from_numpy(z),torch.from_numpy(y))
        loaders[k]=DataLoader(ds,batch_size=batch if k=='train' else eval_batch,shuffle=k=='train',num_workers=0,pin_memory=True)
    def forward(z):
        assert z.ndim==2 and z.shape[1]==10
        return model(z) if dataset=='coveo' else model({'z':z})
    @torch.no_grad()
    def predict(key):
        model.eval();ps=[];ys=[]
        for z,y in loaders[key]:
            ps.append(torch.sigmoid(forward(z.to(device,non_blocking=True))).cpu().numpy());ys.append(y.numpy())
        return np.concatenate(ys).astype(int),np.concatenate(ps)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    train_y=arrays['train'][1]
    weight=float((len(train_y)-train_y.sum())/train_y.sum())
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight],device=device))
    config=dict(dataset=dataset,condition='act_rel_ltlf_only_full_history',seed=42,split_seed=42,
                protocol=reference['protocol'],model=mode,input='z only; N x 10 Boolean full-history satisfaction bits',
                raw_len=0,feature_dim=10,epochs=epochs,patience=patience,batch_size=batch,eval_batch_size=eval_batch,
                monitor=monitor,checkpoint_threshold=.5,threshold_rule='original validation F1 grid 0.05:0.01:0.95' if dataset=='coveo' else 'fixed 0.5',
                optimizer='AdamW',learning_rate=.001,weight_decay=.0001,gradient_clip_norm=1.,positive_weight=weight,
                n_params=sum(p.numel() for p in model.parameters()),train_from_scratch=True,
                feature_sha256=evidence['feature_sha256'],basis_sha256=evidence['basis_sha256'],
                split_sha256=evidence['split_sha256'],reference_run=evidence['reference_run'],
                runner_sha256=sha(Path(__file__)),torch_version=torch.__version__,cuda_version=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),python=sys.version,
                original_model_sha256=reference.get('evaluator_source_sha256',reference.get('source_sha256')))
    for k,frame in frames.items():frame.to_csv(out/f'{k}_ids.csv',index=False)
    cfg=out/'config.json'
    if cfg.exists():assert json.loads(cfg.read_text())==config, 'Configuration changed; choose a new output directory'
    save_json(cfg,config);save_json(HERE/'configs'/f'{dataset}.json',config)
    if (out/'metrics.json').exists() and not args.inference_only:
        print('RETAIN COMPLETED',dataset,flush=True);return
    history=[];best=-float('inf');best_epoch=0;bad=0;best_state=None;start_epoch=1
    checkpoint=out/'last_checkpoint.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert ck['config']==config
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best_score'];best_epoch=ck['best_epoch'];best_state=ck['best_state'];bad=ck['bad'];start_epoch=ck['epoch']+1
        replay.restore_rng(ck['rng'])
    started=time.perf_counter()
    if args.inference_only:
        assert (out/'best_model.pt').exists()
        best_state=torch.load(out/'best_model.pt',map_location='cpu',weights_only=True)
    else:
        for epoch in range(start_epoch,epochs+1):
            if bad>=patience:break
            model.train();losses=[]
            for z,y in loaders['train']:
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(forward(z.to(device,non_blocking=True)),y.to(device,non_blocking=True))
                assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(loss.item())
            vy,vp=predict('val');score=metrics(vy,vp)[monitor]
            if score>best:
                best=score;best_epoch=epoch;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:bad+=1
            record=dict(epoch=epoch,validation_monitor=monitor,validation_score=score,mean_train_loss=float(np.mean(losses)),elapsed_sec=time.perf_counter()-started)
            history.append(record)
            torch.save(dict(config=config,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),best_score=best,best_epoch=best_epoch,best_state=best_state,bad=bad,history=history,rng=replay.rng_state()),checkpoint)
            save_json(out/'epochs.json',history)
            print(dataset,json.dumps(record),flush=True)
    assert best_state is not None
    model.load_state_dict(best_state)
    vy,vp=predict('val')
    threshold=module.choose_threshold(vy,vp,metric='f1')[0] if dataset=='coveo' else .5
    if args.inference_only:
        old_metrics=json.loads((out/'metrics.json').read_text())
        assert threshold==old_metrics['threshold']
    save_json(out/'selection.json',dict(best_epoch=best_epoch,validation_score=best,threshold=threshold,monitor=monitor))
    # Test is evaluated only after checkpoint and threshold have been fixed on validation.
    ty,tp=predict('test')
    assert np.array_equal(ty,frames['test'].label.to_numpy()) and np.isfinite(tp).all()
    for k,y,p in [('val',vy,vp),('test',ty,tp)]:
        pred=frames[k][['session_id','label']].copy()
        pred['probability']=p;pred['threshold']=threshold
        pred.to_csv(out/f'{k}_predictions.csv',index=False)
    torch.save(best_state,out/'best_model.pt')
    result=dict(dataset=dataset,status='new_training',n=len(ty),positive_n=int(ty.sum()),threshold=threshold,
                best_epoch=best_epoch,actual_epochs_ran=history[-1]['epoch'],n_params=config['n_params'],
                **metrics(ty,tp,threshold),validation_metrics=metrics(vy,vp,threshold))
    save_json(out/'metrics.json',result)
    print('COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    for dataset in (list(PREFIX) if args.dataset=='all' else [args.dataset]):run(dataset)
