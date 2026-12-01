"""Validate saved comparison MP4s and extract the complete hoist slide video."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import cv2
import imageio_ffmpeg


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def validate(path, frames, fps, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError('Video digest changed: ' + str(path))
    capture = cv2.VideoCapture(str(path))
    try:
        reported_frames = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_fps = capture.get(cv2.CAP_PROP_FPS)
        if reported_frames != frames or abs(reported_fps-fps) > .001:
            raise ValueError('Video timing differs from manifest: ' + str(path))
        count, dimensions = 0, None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            dimensions = [int(frame.shape[1]), int(frame.shape[0])]
            if dimensions != [1680, 960]:
                raise ValueError('Unexpected video dimensions')
            count += 1
        if count != frames:
            raise ValueError('Video decode did not reach expected final frame')
        return {'video': path.name, 'sha256': expected_sha, 'frames': frames, 'fps': fps,
                'decoded_frames': count, 'all_frames_decoded': True, 'dimensions': dimensions,
                'duration_seconds': frames/fps}
    finally:
        capture.release()


def finalize(directory):
    directory = Path(directory)
    comparison = read(directory/'comparison_manifest.json')
    full = read(directory/'full_sequence_manifest.json')
    if len(comparison['clips']) != 7 or comparison['training_run'] != full['run']:
        raise ValueError('Expected all seven comparisons from the same run')
    clip = full['clips'][0]
    if clip['reference_id'] != '2611280005_3' or clip['start_video_frame'] != 0 or clip['first_rollout_frame'] != 0:
        raise ValueError('Full hoist must be the first video sequence')
    source = directory/full['video']
    if sha(source) != full['video_sha256']:
        raise ValueError('Full video digest mismatch')
    output = directory/'hoist_learned_full_for_slides.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-n',
        '-i', str(source), '-frames:v', str(clip['video_frames']), '-c:v', 'libx264', '-crf', '19',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(output)], check=True)
    slide = {'video': output.name, 'source_video_sha256': sha(source), 'source_start_video_frame': 0,
             'frames': clip['video_frames'], 'fps': full['fps'], 'duration_seconds': clip['video_seconds'],
             'sha256': sha(output), 'full_motion_including_neutral_connections': True,
             'hardware_verified': False, 'run': full['run']}
    (directory/'slides_video_manifest.json').write_text(json.dumps(slide, indent=2)+'\n', encoding='utf8')
    validation = [validate(directory/c['video'], c['video_frames'], comparison['fps'], c['video_sha256'])
                  for c in comparison['clips']]
    validation.append(validate(source, full['video_frames'], full['fps'], full['video_sha256']))
    validation.append(validate(output, slide['frames'], slide['fps'], slide['sha256']))
    for filename, target, expected in (
        ('render_arm_comparison.py', 'renderer_source.txt', comparison['renderer_sha256']),
        ('render_arm_full_sequence.py', 'full_renderer_source.txt', full['renderer_sha256'])):
        renderer = Path(__file__).parent/filename
        if sha(renderer) != expected:
            raise ValueError('Renderer source no longer matches generated artifact')
        shutil.copyfile(renderer, directory/target)
    (directory/'video_validation.json').write_text(json.dumps(validation, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'videos': len(validation), 'all_frames_decoded': True,
                      'comparison_total_seconds': sum(v['duration_seconds'] for v in validation[:7]),
                      'full_seconds': full['video_seconds'], 'slides_seconds': slide['duration_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    finalize(parser.parse_args().directory)
