"""Independent checkpoint reload: only z, saved validation selection, exact test alignment."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
paths=json.loads((HERE/'paths.local.json').read_text())
sys.path.insert(0,str(Path(paths['work_dir'])/'python_packages'))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score,matthews_corrcoef,f1_score
torch.set_num_threads(4)
sources={'coveo':'ltl_integrated_pytorch_behavior_dwell_automaton_experiment.py',
         'electronics':'electronics_ltlf_pipeline.py',
         'cosmetics':'train_cosmetics_first_window_clean_names_v6_withBD_len20_fullfusion.py'}
checks={}
for dataset,filename in sources.items():
    run=HERE/'private/runs'/dataset
    cfg=json.loads((run/'config.json').read_text())
    audit=json.loads((run/'alignment_audit.json').read_text())
    src=HERE/'private/source_lf'/filename
    assert hashlib.sha256(src.read_bytes()).hexdigest()==cfg['original_model_sha256']
    spec=importlib.util.spec_from_file_location('verify_'+dataset,src)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    if dataset=='coveo':
        model=module.MLPBinaryClassifier(10,hidden_dim=64,dropout=.1)
        ids=pd.read_csv(paths['coveo_data'],usecols=['session_id_hash'],dtype=str).session_id_hash
        z=np.load(audit['feature_path'])
    else:
        model=(module.FusionClassifier('verification_only',n_products=0,n_categories=0,z_dim=10)
               if dataset=='electronics' else module.CosmeticsPredictor(mode='z_only',z_dim=10))
        with np.load(audit['feature_path']) as data:
            ids=data['session_id_hash'];z=data['Z'].astype(np.float32)
    lookup=pd.Index(ids)
    assert lookup.is_unique and z.shape==(len(ids),10)
    assert sum(p.numel() for p in model.parameters())==cfg['n_params']
    assert not any('raw_encoder' in key for key in model.state_dict())
    model.load_state_dict(torch.load(run/'best_model.pt',map_location='cpu',weights_only=True))
    model=model.cuda().eval()
    max_diff=0.;vp=None;vy=None
    with torch.no_grad():
        for split in ['val','test']:
            saved=pd.read_csv(run/f'{split}_predictions.csv',dtype={'session_id':str})
            idx=lookup.get_indexer(saved.session_id)
            assert (idx>=0).all()
            matrix=z[idx];prob=[]
            for start in range(0,len(matrix),cfg['eval_batch_size']):
                inp=torch.from_numpy(matrix[start:start+cfg['eval_batch_size']]).cuda()
                logits=model(inp) if dataset=='coveo' else model({'z':inp})
                prob.append(torch.sigmoid(logits).cpu().numpy())
            p=np.concatenate(prob); y=saved.label.to_numpy()
            diff=float(np.max(np.abs(p-saved.probability.to_numpy())))
            assert diff<6e-8,(dataset,split,diff)
            max_diff=max(max_diff,diff)
            if split=='val':vp=p;vy=y
    epochs=json.loads((run/'epochs.json').read_text())
    selected=json.loads((run/'selection.json').read_text())
    scores=np.array([row['validation_score'] for row in epochs])
    best=epochs[int(np.argmax(scores))]['epoch']
    assert best==selected['best_epoch']
    t=module.choose_threshold(vy,vp,metric='f1')[0] if dataset=='coveo' else .5
    assert t==selected['threshold']
    score={'F1':lambda: f1_score(vy,vp>=.5), 'AP':lambda: average_precision_score(vy,vp),
           'MCC':lambda: matthews_corrcoef(vy,vp>=.5)}[cfg['monitor']]()
    assert abs(score-selected['validation_score'])<1e-12
    checks[dataset]=dict(checkpoint_reload_pass=True,input_fields=['z'],input_dimension=10,
                         no_raw_encoder_parameters=True,n_params=cfg['n_params'],
                         max_probability_csv_roundtrip_difference=max_diff,
                         validation_selected_epoch=best,validation_threshold=t,
                         best_model_sha256=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest(),
                         predictions_sha256=hashlib.sha256((run/'test_predictions.csv').read_bytes()).hexdigest())
    print(dataset,json.dumps(checks[dataset]),flush=True)
(HERE/'audit/checkpoint_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
