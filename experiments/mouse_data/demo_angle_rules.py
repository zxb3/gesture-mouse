"""MediaPipe finger-angle mouse control without a TCN classifier."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "client"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from demo import release_buttons, send_action
from finger_control import FingerMouse
from hand_landmarks import pose_from_landmarks
from preview_camera import LatestCamera


EDGES=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
       (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17))
TEXT={0:'NEUTRAL',1:'INDEX ONLY',2:'MIDDLE ONLY',3:'BOTH FINGERS'}


def finger_angles(points,width,height):
    if not points.any():return None
    metric=points*np.asarray([width,height,width],np.float32);out=[]
    for a,b,c in ((5,6,7),(9,10,11)):
        u=metric[a]-metric[b];v=metric[c]-metric[b];d=np.linalg.norm(u)*np.linalg.norm(v)
        out.append(float(np.degrees(np.arccos(np.clip(np.dot(u,v)/d,-1,1)))) if d>1e-6 else None)
    return out


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    import mediapipe as mp
    task=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    camera=LatestCamera(args.camera,cv2.CAP_DSHOW);title='Finger angle mouse | Space toggles control'
    frames=0;started=perf_counter();prior_ms=-1
    states=[False,False];counts=Counter();angle_rows=[];actions_count=Counter();executed_count=Counter()
    mouse=None;screen=None;enabled=False;held=set()
    if args.mouse:
        import pyautogui
        mouse=pyautogui;screen=mouse.size();mouse.FAILSAFE=True
    controller=FingerMouse(bend_angle=149,release_angle=154,
        index_bend_angle=args.index_bent,middle_bend_angle=args.middle_bent,
        index_release_angle=args.index_straight,middle_release_angle=args.middle_straight,
        press_seconds=args.press_ms/1000)
    thresholds={'index_bent_deg':args.index_bent,'index_straight_deg':args.index_straight,
                'middle_bent_deg':args.middle_bent,'middle_straight_deg':args.middle_straight,
                'press_ms':args.press_ms,'mouse_control_available':args.mouse,
                'source':'fit on rounds 01-02, held-out round 03','tcn_used':False}
    (args.output/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n',encoding='utf-8')
    def release_held():
        if mouse is not None and held:
            release_buttons(mouse,held)

    with (args.output/'events.jsonl').open('w',encoding='utf-8',buffering=1) as stream:
      try:
        while True:
            sample=camera.read();h,w=sample.image.shape[:2];seconds=sample.captured_at-started
            raw=cv2.flip(sample.image,1)
            timestamp=max(prior_ms+1,round(seconds*1000));prior_ms=timestamp
            result=task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)),timestamp)
            hands=sorted(result.hand_landmarks,key=lambda hand:hand[0].x)[:2]
            points=[]
            for hand in hands:points.append(np.asarray([(p.x,p.y,p.z) for p in hand],np.float32))
            selected=points[0] if points else None
            try:
                angles=finger_angles(selected,w,h) if selected is not None else None
                pose=pose_from_landmarks(selected.tolist(),w,h) if selected is not None else None
            except ValueError:
                angles=pose=None
            if angles is None or pose is None or any(a is None for a in angles):
                states=[False,False];label='NO HAND'
                pose=None
            else:
                for i,(a,bent,straight) in enumerate(zip(angles,(args.index_bent,args.middle_bent),(args.index_straight,args.middle_straight))):
                    if a is None:states[i]=False
                    elif a<=bent:states[i]=True
                    elif a>=straight:states[i]=False
                label=TEXT[int(states[0])+2*int(states[1])]
                angle_rows.append(angles)
            frame_actions=controller.update(pose,seconds)
            frame_executed=[]
            for action in frame_actions:
                actions_count[action.kind]+=1
                if not enabled or mouse is None:continue
                try:
                    if action.kind=='button_down':held.add(action.button)
                    send_action(mouse,action,screen)
                    if action.kind=='button_up':held.discard(action.button)
                    executed_count[action.kind]+=1;frame_executed.append(asdict(action))
                except mouse.FailSafeException:
                    enabled=False;release_held();controller.reset()
            counts[label]+=1;frames+=1
            canvas=raw.copy()
            for hand_points in points:
                xy=np.round(hand_points[:,:2]*[w,h]).astype(int)
                for a,b in EDGES:cv2.line(canvas,tuple(xy[a]),tuple(xy[b]),(50,230,50),2,cv2.LINE_AA)
                for x,y in xy:cv2.circle(canvas,(int(x),int(y)),3,(0,25,255),-1)
            a,b=angles if angles else (None,None)
            atxt=f'index PIP {a:.0f} deg | middle PIP {b:.0f} deg' if a is not None and b is not None else 'no hand'
            mode='MOUSE ACTIVE' if enabled else ('MOUSE DISABLED' if mouse is None else 'PREVIEW | SPACE TO ENABLE MOUSE')
            lines=[(f'ANGLE RULES | TCN OFF | {mode}',(0,245,245)),
                   (f'{label} | index <= {args.index_bent:.0f} / straight >= {args.index_straight:.0f}',(0,245,245)),
                   (atxt+' | middle <= '+f'{args.middle_bent:.0f} / straight >= {args.middle_straight:.0f}',(0,245,245)),
                   (controller.status+' | Space toggle | Esc/Q quit',(255,255,255)),
                   ('Straight + open thumb to arm | index=left | middle=right | thumb closed=scroll',(255,255,255)),
                   ('Move cursor to top-left for emergency stop',(255,255,255))]
            for y,(text,color) in zip((25,53,80,107,134,161),lines):cv2.putText(canvas,text,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.50,color,2,cv2.LINE_AA)
            cv2.imshow(title,canvas)
            stream.write(json.dumps({'frame':frames,'seconds':seconds,'hand_count':len(hands),'angles_deg':angles,'states_bent':states,
                'label':label,'mouse_enabled':enabled,'controller_status':controller.status,
                'suggested_actions':[asdict(x) for x in frame_actions],'executed_actions':frame_executed,
                'system_input_sent':bool(frame_executed),'tcn_used':False})+'\n')
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
            if key==ord(' ') and mouse is not None:
                release_held();enabled=not enabled
                if enabled:
                    px,py=mouse.position()
                    controller.reset(position=((px-8)/(screen[0]-17),(py-8)/(screen[1]-17)))
                else:controller.reset()
      finally:
        try:release_held()
        finally:camera.close();task.close();cv2.destroyAllWindows()
    summary={'frames':frames,'elapsed_seconds':perf_counter()-started,'prediction_counts':dict(counts),
             'mean_angles_deg':np.mean(angle_rows,axis=0).tolist() if angle_rows else None,
             'suggested_actions':dict(actions_count),'executed_actions':dict(executed_count),
             'thresholds':thresholds,'tcn_used':False,'system_input_sent':bool(executed_count)}
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',type=Path,default=Path('models/hand_landmarker.task'));p.add_argument('--camera',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index-bent',type=float,default=148);p.add_argument('--index-straight',type=float,default=153)
    p.add_argument('--middle-bent',type=float,default=150);p.add_argument('--middle-straight',type=float,default=155)
    p.add_argument('--press-ms',type=float,default=100);p.add_argument('--mouse',action='store_true',help='Enable mouse control with Space')
    main(p.parse_args())
