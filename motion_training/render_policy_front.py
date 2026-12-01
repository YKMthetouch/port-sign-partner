"""Render an existing learned policy with a front camera and brighter lighting.

Only visualization changes. Dynamics, references, checkpoint and rollout seeds
are identical to the original training script's video function.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import mujoco
import torch
from stable_baselines3 import PPO
from tracking_env import G1TrackingEnv
from train_tracking import render_video,atomic_json,digest

class FrontViewEnv(G1TrackingEnv):
    def render(self):
        if self.renderer is None:
            self.model.vis.headlight.ambient[:]=[.5,.5,.5]
            self.model.vis.headlight.diffuse[:]=[.9,.9,.9]
            self.renderer=mujoco.Renderer(self.model,height=480,width=640)
        camera=mujoco.MjvCamera()
        # MuJoCo azimuth=200 places the camera on +X (the robot's front).
        camera.lookat[:]=[0,0,.9];camera.distance=2.5;camera.azimuth=200;camera.elevation=-10
        self.renderer.update_scene(self.data,camera=camera)
        return self.renderer.render()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args();run=args.run_dir.resolve()
    evaluation=json.loads((run/'evaluation.json').read_text(encoding='utf-8'))
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    policy_path=run/'policy_best.zip'
    if evaluation.get('training_performed') is not True or digest(policy_path)!=evaluation['artifacts_sha256'][policy_path.name]:
        raise ValueError('Expected verified completed training checkpoint')
    if digest(config['source_model_path'])!=config['source_model_sha256']:
        raise ValueError('Source model changed')
    torch.set_num_threads(4)
    model=PPO.load(policy_path,device='cpu')
    destination=run/'learned_policy_front.mp4'
    report=render_video(model,config['source_model_path'],run/'dataset',destination,
        environment_class=FrontViewEnv,preview_prefix='front_policy_preview')
    report.update(checkpoint_sha256=digest(policy_path),camera={'azimuth':200,'elevation':-10,'distance':2.5,'lookat':[0,0,.9]},
        physics_changed=False,headlight={'ambient':[.5,.5,.5],'diffuse':[.9,.9,.9]},
        renderer_script_sha256=digest(__file__))
    atomic_json(destination.with_suffix('.json'),report)
    print(json.dumps({'file':str(destination),'frames':report['frames'],'duration_seconds':report['duration_seconds'],
        'all_segments_completed':not any(s['terminated_early'] for s in report['segments'])}))

if __name__=='__main__':main()
