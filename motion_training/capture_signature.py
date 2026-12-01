"""Dense body-relative descriptors of the supplied conditional FK previews."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def signature(preview):
    frames=preview['frames'];fps=preview['fps']
    def body(name):return np.array([f[name] for f in frames],dtype=float)
    left=body('left_shoulder_pitch_link');right=body('right_shoulder_pitch_link')
    mid=(left+right)/2
    y=left-right;y/=np.linalg.norm(y,axis=1)[:,None]
    z=mid-body('pelvis');z-=y*np.sum(z*y,axis=1)[:,None];z/=np.linalg.norm(z,axis=1)[:,None]
    x=np.cross(y,z);x/=np.linalg.norm(x,axis=1)[:,None]
    basis=np.stack([x,y,z],axis=2)
    wrists=[np.einsum('nji,nj->ni',basis,body(side+'_wrist_yaw_link')-mid) for side in ('left','right')]
    smooth=[gaussian_filter1d(a,.06*fps,axis=0,mode='nearest') for a in wrists]
    both_high=(smooth[0][:,2]>.12)&(smooth[1][:,2]>.12)
    indices=np.flatnonzero(both_high)
    separation=np.linalg.norm(smooth[0]-smooth[1],axis=1)
    ydiff=smooth[0][:,1]-smooth[1][:,1]
    periods=[]
    if len(indices):
        splits=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        periods=[{'start_s':float(p[0]/fps),'end_s':float(p[-1]/fps),'duration_s':float((p[-1]-p[0])/fps)} for p in splits if len(p)/fps>.1]
    hands={}
    for side,a in zip(('left','right'),smooth):
        axes={}
        for axis,column in zip(('forward_x','left_y','up_z'),a.T):
            peaks,_=find_peaks(column,prominence=.04,distance=int(.2*fps))
            troughs,_=find_peaks(-column,prominence=.04,distance=int(.2*fps))
            if len(indices):
                peaks=peaks[both_high[peaks]];troughs=troughs[both_high[troughs]]
            axes[axis]={'range_all_m':float(np.ptp(column)),
                'range_both_high_m':float(np.ptp(column[indices])) if len(indices) else None,
                'high_peaks_s':(peaks/fps).tolist(),'high_troughs_s':(troughs/fps).tolist()}
        hands[side]=axes
    high_sep=separation[indices] if len(indices) else np.array([])
    return {'format':'g1_capture_signature/v1','archive_sha256':preview['archive_sha256'],'fps':fps,
        'frame_count':len(frames),'basis':'shoulder left-right axis, orthogonalized pelvis-to-shoulder-midpoint up; forward is cross product',
        'both_wrists_above_shoulder_12cm_periods':periods,
        'both_high_wrist_separation_min_m':float(np.min(high_sep)) if len(high_sep) else None,
        'both_high_wrist_separation_max_m':float(np.max(high_sep)) if len(high_sep) else None,
        'both_high_left_wrist_crosses_right_y':bool(np.any(ydiff[indices]<-.02)) if len(indices) else False,
        'both_high_left_minus_right_y_min_m':float(np.min(ydiff[indices])) if len(indices) else None,
        'hands':hands,'source_interpretation_confirmed':False,'signal_intent':'unassigned'},np.stack(smooth,axis=1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('preview',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();result,curves=signature(json.loads(args.preview.read_text(encoding='utf-8')))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(args.output.with_suffix('.npz'),wrists_in_body_frame=curves)
    print(json.dumps(result))
