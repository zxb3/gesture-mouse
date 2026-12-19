"""Segment actual MediaPipe finger motion and fit a session-held-out TCN."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "experiments/legacy_pipeline"))

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ipn_data import sha256
from landmark_features import encode_hand
from landmark_model import LandmarkGestureNet
from mouse_pseudo import LABELS, causal_indices
from train_rgb import atomic_save


def read_session(folder):
    meta=json.loads((folder/'session.json').read_text())
    if meta['status']!='complete' or meta['split'] not in ('train','val'):
        raise ValueError(f'Bad calibration session: {folder}')
    rows=[json.loads(line) for line in (folder/'teacher_frames.jsonl').read_text().splitlines()]
    with np.load(folder/'teacher_points.npz',allow_pickle=False) as z:
        points,times=z['points'],z['timestamps']
    if len(rows)!=len(times)!=len(points):raise ValueError('Session arrays differ in length')
    features=np.zeros((len(times),2,72),np.float32)
    for i,hand in enumerate(points[:,0]):
        if hand.any():features[i,0]=encode_hand(hand,meta['width'],meta['height'])
    return meta,rows,times,points,features


def intervals(times,angles):
    """Hysteretic finger states: 110 degrees bent, 150 degrees straight."""
    states=[];bent=[False,False]
    for pair in angles:
        if not np.isfinite(pair).all():states.append('unknown');bent=[False,False];continue
        for f,a in enumerate(pair):
            if a<=110:bent[f]=True
            elif a>=150:bent[f]=False
        if bent==[True,False]:s='left_click'
        elif bent==[False,True]:s='right_click'
        elif bent==[True,True]:s='other'
        elif pair[0]>=150 and pair[1]>=150:s='neutral'
        else:s='transition'
        states.append(s)
    found=[];i=0
    while i<len(states):
        j=i+1
        while j<len(states) and states[j]==states[i]:j+=1
        if states[i] in ('left_click','right_click','other') and times[j-1]-times[i]>=.32:
            found.append((states[i],float(times[i]),float(times[j-1])))
        i=j
    return found,states


def make_windows(root):
    sessions=[]
    for folder in sorted(root.glob('round_*')):
        if (folder/'annotation.json').exists():
            meta,rows,times,points,features=read_session(folder)
            sessions.append((folder,meta,rows,times,points,features))
    if not sessions:raise ValueError('No annotated complete sessions')
    if len(sessions)<3:raise ValueError('Need at least three complete rounds for train and held-out validation')
    # The final recorded round is held out as a whole, regardless of the capture prompt metadata.
    for index,session in enumerate(sessions):session[1]['split']='val' if index==len(sessions)-1 else 'train'
    train_sessions=[s for s in sessions if s[1]['split']=='train']
    val_sessions=[s for s in sessions if s[1]['split']=='val']
    if not train_sessions or not val_sessions:raise ValueError('Need separate train and validation rounds')
    records=[];X=[];y=[];splits=[];counts={}
    for folder,meta,rows,times,points,features in sessions:
        angles=np.asarray([[r['index_angle'],r['middle_angle']] if r['index_angle'] is not None else [np.nan,np.nan] for r in rows])
        bouts,states=intervals(times,angles);counts[folder.name]=Counter(x[0] for x in bouts)
        exclude=np.zeros(len(times),bool)
        for label,start,end in bouts:
            exclude |= (times>=start-.65)&(times<=end+.45)
            # Sample several ends during a hold so the small personal dataset has
            # real temporal examples; the whole recording remains in one split.
            ends=np.arange(end+.12,max(start+.35,end+.13),.2)
            for clip_end in ends:
                indices=causal_indices(times,clip_end)
                clip=features[indices]
                if np.any(clip[:,0,-1]>.5):
                    X.append(clip);y.append(LABELS.index(label));splits.append(meta['split'])
                    records.append({'window_id':f'{len(records):04d}','session':folder.name,'split':meta['split'],'label':label,
                                    'bout_start':start,'bout_end':end,'window_end':float(clip_end)})
        # Stable open-palm/background windows: away from every bent-finger bout.
        end=float(times[0]+1.6)
        while end<float(times[-1]):
            idx=np.searchsorted(times,end)
            window=causal_indices(times,end)
            if (idx<len(states) and states[idx]=='neutral' and not exclude[window].any()
                    and features[window,0,-1].sum()>=12):
                X.append(features[window]);y.append(LABELS.index('neutral'));splits.append(meta['split'])
                records.append({'window_id':f'{len(records):04d}','session':folder.name,'split':meta['split'],'label':'neutral','window_end':end})
                end+=.8
            else:end+=.2
    if not X:raise ValueError('No labeled motion windows found')
    review_path=root.parent/'model'/'manual_reviews.jsonl'
    reviews={}
    if review_path.exists():
        for line in review_path.read_text().splitlines():
            row=json.loads(line);reviews[row['window_id']]=row
    kept=[];human_y=[];human_splits=[];human_records=[]
    for i,(clip,label,split,row) in enumerate(zip(X,y,splits,records)):
        review=reviews.get(row['window_id'])
        if review is None or review['decision'] in ('skip','reject'):continue
        final_label=review['label'] if review['decision'] in ('accept','relabel') else None
        if final_label not in LABELS:continue
        row=dict(row,automatic_label=LABELS[int(label)],label=final_label,
                 human_reviewed=bool(review.get('human_reviewed')))
        kept.append(clip);human_y.append(LABELS.index(final_label));human_splits.append(split);human_records.append(row)
    if not human_records:raise ValueError('No human-reviewed windows available; review clips before training')
    X=np.asarray(kept,np.float32);y=np.asarray(human_y,np.int64);splits=np.asarray(human_splits);records=human_records
    report={'label_order':list(LABELS),'windows':len(y),'class_counts':{
       split:{LABELS[i]:int(((splits==split)&(y==i)).sum()) for i in range(4)} for split in ('train','val')},
       'bouts_by_session':{k:dict(v) for k,v in counts.items()},'split_rule':'whole recording rounds',
       'label_source':'MediaPipe skeleton geometry, per-frame 110/150 degree hysteresis, followed by saved human review',
       'reviewed_windows':len(records),'review_source_sha256':sha256(review_path),
       'angles_are_manual_truth':False,'system_input_sent':False}
    if any(v[c]<2 for v in report['class_counts'].values() for c in LABELS):
        raise ValueError('Every action needs at least two windows in both train and validation; collect or review more clips')
    return X,y,splits,records,report


def evaluate(model,loader,device):
    model.eval();cm=np.zeros((4,4),np.int64)
    with torch.inference_mode():
        for x,t in loader:
            p=model(x.to(device)).argmax(1).cpu().numpy();np.add.at(cm,(t.numpy(),p),1)
    tp=np.diag(cm);prec=np.divide(tp,cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0)
    rec=np.divide(tp,cm.sum(1),out=np.zeros(4),where=cm.sum(1)>0)
    f=np.divide(2*prec*rec,prec+rec,out=np.zeros(4),where=prec+rec>0)
    return {'accuracy':float(tp.sum()/max(cm.sum(),1)),'macro_f1':float(f.mean()),
      'confusion_matrix':cm.tolist(),'per_class':{LABELS[i]:{'precision':float(prec[i]),'recall':float(rec[i]),'f1':float(f[i]),'support':int(cm[i].sum())} for i in range(4)}}


def train(args):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    X,y,splits,records,report=make_windows(args.sessions)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'dataset_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'clips.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    np.savez_compressed(args.output/'clips.npz',features=X,targets=y,splits=splits)
    model=LandmarkGestureNet(classes=4).to(args.device)
    train_mask=splits=='train';val_mask=splits=='val'
    train_counts=np.bincount(y[train_mask],minlength=4)
    weights=torch.tensor(train_counts.sum()/(4*np.maximum(train_counts,1)),dtype=torch.float32,device=args.device)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    loaders={k:DataLoader(TensorDataset(torch.from_numpy(X[splits==k]),torch.from_numpy(y[splits==k])),batch_size=16,shuffle=k=='train') for k in ('train','val')}
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    best=-1.;history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        for x,t in loaders['train']:
            optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(x.to(args.device)),t.to(args.device));loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        score=evaluate(model,loaders['val'],args.device);history.append({'epoch':epoch,**score})
        if score['macro_f1']>best:
            best=score['macro_f1'];atomic_save({'config':{'labels':list(LABELS),'classes':4,'variant':'temporal','seed':42,'epochs':args.epochs,'dataset_sha256':sha256(args.output/'clips.npz'),'split_unit':'recording_round','feature_source':'MediaPipe 21-point skeleton','system_input_sent':False},'model':{n:v.detach().cpu().clone() for n,v in model.state_dict().items()}},args.output/'best.pt')
            (args.output/'best_validation.json').write_text(json.dumps(score,indent=2)+'\n')
        schedule.step()
    (args.output/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
    result={'status':'complete','epochs':args.epochs,'best_macro_f1':best,'checkpoint_sha256':sha256(args.output/'best.pt'),'dataset':report,'validation':json.loads((args.output/'best_validation.json').read_text()),'system_input_sent':False,'live_accuracy':'not_measured'}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sessions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--device',default='cpu');train(p.parse_args())
