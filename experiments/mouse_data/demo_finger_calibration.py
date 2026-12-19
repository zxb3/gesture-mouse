"""Local webcam preview for the manually reviewed four-class finger TCN."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from landmark_features import encode_hand
from landmark_model import LandmarkGestureNet
from mouse_pseudo import LABELS, causal_indices
from preview_camera import LatestCamera


TEXT={'neutral':'NEUTRAL','left_click':'INDEX ONLY','right_click':'MIDDLE ONLY','other':'BOTH FINGERS'}
EDGES=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
       (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17))


def main(args):
    torch.set_num_threads(4)
    checkpoint=torch.load(args.weights,map_location='cpu',weights_only=True)
    config=checkpoint['config']
    if config.get('labels')!=list(LABELS) or config.get('classes')!=4 or config.get('feature_source')!='MediaPipe 21-point skeleton':
        raise ValueError('Not a compatible finger calibration checkpoint')
    model=LandmarkGestureNet(variant='temporal',classes=4).eval()
    model.load_state_dict(checkpoint['model'])
    import mediapipe as mp
    task=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    camera=LatestCamera(args.camera,cv2.CAP_DSHOW);title='Personal finger TCN - mouse disabled'
    args.output.mkdir(parents=True,exist_ok=False)
    timeline=deque(maxlen=512);values=deque(maxlen=512);last_sample=None;latest=None;frames=0;started=perf_counter();prior_ms=-1
    counts={'fingers':0,'fps_samples':[],'predictions':{k:0 for k in LABELS}}
    with (args.output/'events.jsonl').open('w',encoding='utf-8',buffering=1) as stream:
      try:
        while True:
            sample=camera.read();raw=sample.image;h,w=raw.shape[:2];seconds=sample.captured_at-started
            timestamp=max(prior_ms+1,round(seconds*1000));prior_ms=timestamp
            result=task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)),timestamp)
            features=np.zeros((2,72),np.float32);points=np.zeros((2,21,3),np.float32)
            hands=sorted(result.hand_landmarks,key=lambda hand:hand[0].x)[:2]
            for slot,hand in enumerate(hands):
                coords=np.asarray([(p.x,p.y,p.z) for p in hand],np.float32)
                encoded=encode_hand(coords,w,h)
                if encoded[-1]:features[slot]=encoded;points[slot]=coords
            frames+=1;timeline.append(seconds);values.append(features)
            if last_sample is not None and seconds-timeline[-2]>.25:
                timeline.clear();values.clear();timeline.append(seconds);values.append(features)
            if last_sample is None or seconds-last_sample+1e-8>=.1:
                indices=causal_indices(timeline,seconds)
                clip=np.asarray(values,dtype=np.float32)[indices]
                with torch.inference_mode():prob=model(torch.from_numpy(clip).unsqueeze(0)).softmax(-1)[0]
                confidence,label=prob.max(0);latest={'meaning':LABELS[int(label)],'confidence':float(confidence),
                    'window_ready':seconds-timeline[0]+1e-8>=1.5,'probabilities':prob.tolist()}
                last_sample=seconds;counts['predictions'][latest['meaning']]+=1
            canvas=raw.copy()
            for hand in range(2):
                xy=np.round(points[hand,:,:2]*[w,h]).astype(int)
                if not points[hand].any():continue
                for a,b in EDGES:cv2.line(canvas,tuple(xy[a]),tuple(xy[b]),(50,230,50),2,cv2.LINE_AA)
                for x,y in xy:cv2.circle(canvas,(int(x),int(y)),3,(0,25,255),-1)
            name=TEXT[latest['meaning']] if latest else 'WARMING UP'
            confidence=latest['confidence'] if latest else 0.
            ready=latest['window_ready'] if latest else False
            shown=cv2.flip(canvas,1)
            for y,text in [(25,'PERSONAL FINGER TCN | MOUSE DISABLED'),
                (53,f'{name}  {confidence:.2f}  |  '+('ready' if ready else 'warming up (1.5s)')),
                (80,f"index PIP {angles(points[0],w,h)[0]:.0f} deg | middle PIP {angles(points[0],w,h)[1]:.0f} deg" if points[0].any() else 'no hand'),
                (107,'Esc/Q quit | no system mouse input')]:cv2.putText(shown,text,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,245,245),2,cv2.LINE_AA)
            cv2.imshow(title,shown)
            elapsed=(perf_counter()-sample.captured_at)*1000
            stream.write(json.dumps({'frame':frames,'seconds':seconds,'hand_count':len(hands),**(latest or {}),
                'points':points.tolist(),'capture_age_ms':elapsed,'system_input_sent':False})+'\n')
            if frames%30==0:counts['fps_samples'].append(frames/max(perf_counter()-started,.001))
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
      finally:
        camera.close();task.close();cv2.destroyAllWindows()
    summary={'frames':frames,'elapsed_seconds':perf_counter()-started,'mean_sampled_fps':float(np.mean(counts['fps_samples'])) if counts['fps_samples'] else None,
        'prediction_counts':counts['predictions'],'checkpoint_sha256':config['dataset_sha256'],
        'system_input_sent':False,'live_accuracy':'not_measured'}
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))


def angles(points,width,height):
    if not points.any():return 0.,0.
    metric=points*np.asarray([width,height,width],np.float32);out=[]
    for a,b,c in ((5,6,7),(9,10,11)):
        u=metric[a]-metric[b];v=metric[c]-metric[b];d=np.linalg.norm(u)*np.linalg.norm(v)
        out.append(float(np.degrees(np.arccos(np.clip(np.dot(u,v)/d,-1,1)))) if d>1e-6 else 0.)
    return tuple(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True);p.add_argument('--task',type=Path,default=Path('models/hand_landmarker.task'));p.add_argument('--camera',type=int,default=0);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
