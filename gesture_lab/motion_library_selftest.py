"""Read-only smoke test of the updated local dashboard and supplied recording."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ORIGIN = 'http://127.0.0.1:8765'


def get(path):
    with urlopen(ORIGIN + path, timeout=10) as response:
        assert response.status == 200
        return json.load(response)


def main():
    before = get('/api/state')
    assert before['desk']['mode'] == 'mock' and before['phase'] == 'idle'
    catalog = get('/api/motions')
    ready = [clip for clip in catalog['clips'] if clip['state'] == 'ready_raw']
    assert ready, 'No readable recording'
    reviewed = []
    for clip in ready:
        raw = get('/api/motions/' + clip['id'])
        assert raw['id'] == clip['id'] and raw['frame_count'] == len(raw['arrays']['dof_pos'])
        assert raw['robot_execution_allowed'] is False
        record = {'id': clip['id'], 'frames': raw['frame_count'], 'fps': raw['fps'],
                  'duration_seconds': raw['duration_seconds'], 'mapping': raw['mapping']}
        if raw.get('kinematic_preview_url'):
            expected = '/api/motions/' + clip['id'] + '/kinematics'
            assert raw['kinematic_preview_url'] == expected
            body = get(expected)
            assert body['archive_sha256'] == raw['provenance']['archive_sha256']
            assert body['frame_count'] == raw['frame_count'] == len(body['frames'])
            assert body['profile_applies_to_recording'] == 'unconfirmed'
            assert body['robot_execution_allowed'] is False
            record.update(conditional_fk_bodies=len(body['body_names']), conditional_fk_frames=len(body['frames']))
        archive = ROOT.parent/'motion'/clip['source_file']
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == raw['provenance']['archive_sha256']
        reviewed.append(record)
    after = get('/api/state')
    assert before['session_id'] == after['session_id'] and after['phase'] == 'idle'
    assert not after['desk']['camera']['running'] and not after['desk']['sensors']['running']
    assert after['desk']['command'] is None
    report = {'passed': True, 'scope': 'Actual local HTTP GETs only; raw recording and conditional FK preview',
        'robot_commands_sent': False, 'microphone_used': False, 'audio_played': False,
        'source_files_unchanged': True, 'reviewed': reviewed,
        'unavailable': [{'file': c['source_file'], 'state': c['state']} for c in catalog['clips'] if c['state'] != 'ready_raw']}
    target = ROOT/'runs/motion_capsules_validation/http_integration.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed':True,'readable_clips':len(reviewed),'unavailable_clips':len(report['unavailable'])}))


if __name__ == '__main__': main()
