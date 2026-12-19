"""Human review of TCN training windows with raw video, skeleton, and angles."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from audit_landmarks import EDGES
from mouse_pseudo import LABELS


KEYS={ord('1'):LABELS[0],ord('2'):LABELS[1],ord('3'):LABELS[2],ord('4'):LABELS[3]}
TEXT={'neutral':'NEUTRAL / STRAIGHT','left_click':'INDEX ONLY','right_click':'MIDDLE ONLY','other':'BOTH FINGERS'}


def review(args):
    folder=args.model
    rows=[json.loads(line) for line in (folder/'clips.jsonl').read_text().splitlines()]
    for i,row in enumerate(rows):row.setdefault('window_id',f'{i:04d}')
    sessions=args.sessions
    decisions={}
    path=folder/'manual_reviews.jsonl'
    if path.exists() and not args.redo:
        for line in path.read_text().splitlines():
            row=json.loads(line);decisions[row['window_id']]=row
    pending=[(i,r) for i,r in enumerate(rows) if r['window_id'] not in decisions]
    for session_name in sorted({r['session'] for _,r in pending}):
        session=sessions/session_name
        if not (session/'teacher_points.npz').exists():
            raise FileNotFoundError(f'Run MediaPipe annotation first: {session}')
    points={};times={};caps={};angles_by_session={}
    for name in sorted({r['session'] for _,r in pending}):
        session=sessions/name
        data=np.load(session/'teacher_points.npz',allow_pickle=False)
        points[name]=data['points'];times[name]=data['timestamps']
        angles_by_session[name]=[json.loads(line) for line in (session/'teacher_frames.jsonl').read_text().splitlines()]
        caps[name]=cv2.VideoCapture(str(session/'video.avi'))
        if not caps[name].isOpened():raise OSError(f'Cannot read {session}/video.avi')
    font=cv2.FONT_HERSHEY_SIMPLEX
    try:
        for ordinal,(index,row) in enumerate(pending,1):
            name=row['session'];t=times[name];p=points[name];cap=caps[name]
            end=float(row['window_end']);sample_times=end-np.arange(15,-1,-1)*.1
            indices=np.maximum(0,np.searchsorted(t,sample_times+1e-8,side='right')-1)
            angles=angles_by_session[name][indices[-1]]
            offset=0
            while True:
                frame_index=int(indices[offset]);cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index);ok,image=cap.read()
                if not ok:raise OSError(f'Cannot decode {name} frame {frame_index}')
                h,w=image.shape[:2];hand=p[frame_index,0]
                xy=np.round(hand[:,:2]*[w,h]).astype(int)
                for a,b in EDGES:
                    cv2.line(image,tuple(xy[a]),tuple(xy[b]),(50,230,50),2,cv2.LINE_AA)
                for x,y in xy:cv2.circle(image,(int(x),int(y)),3,(0,30,255),-1)
                image=cv2.flip(image,1)
                info=[f"{ordinal}/{len(pending)}  {row['session']}  t={t[frame_index]:.2f}s",
                      f"PROPOSED: {TEXT[row['label']]}   split={row['split']}",
                      f"INDEX PIP={angles['index_angle']:.1f}  MIDDLE PIP={angles['middle_angle']:.1f} deg",
                      "A accept | 1 neutral | 2 index | 3 middle | 4 both | R reject | N skip | Q quit"]
                for j,line in enumerate(info):cv2.putText(image,line,(8,22+j*23),font,.52,(0,255,255),1,cv2.LINE_AA)
                cv2.imshow('Review personal TCN labels',image)
                key=cv2.waitKey(100)&255
                if key in (ord('n'),):break
                if key in (27,ord('q')):return
                label=KEYS.get(key)
                decision='accept' if key==ord('a') else 'reject' if key==ord('r') else 'relabel' if label else None
                if key==ord('a'):label=row['label']
                if decision:
                    record={'window_id':row['window_id'],'decision':decision,'label':label,
                            'proposed_label':row['label'],'reviewer':'user','human_reviewed':True,
                            'session':name,'window_end':end}
                    with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
                    decisions[row['window_id']]=record;break
                offset=(offset+1)%len(indices)
    finally:
        for cap in caps.values():cap.release()
        cv2.destroyAllWindows()
    print(json.dumps({'reviewed':len(decisions),'remaining':len(rows)-len(decisions),'reviews':str(path)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',type=Path,required=True);parser.add_argument('--sessions',type=Path,required=True);parser.add_argument('--redo',action='store_true');review(parser.parse_args())
