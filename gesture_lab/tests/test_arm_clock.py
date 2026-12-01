"""Cross-runtime wire deadlines share QPC, not GetTickCount64 on Windows."""
import json
from pathlib import Path
import subprocess
import unittest

from arm_clock import now,details,CLOCK_ID

ROOT=Path(__file__).resolve().parents[1]
SDK=ROOT.parent/'humanoid_hackathon_env/.pixi/envs/default/python.exe'


class ClockTests(unittest.TestCase):
    @unittest.skipUnless(SDK.is_file(),'Prepared SDK environment unavailable')
    def test_sdk_and_app_clock_have_same_origin_and_high_resolution(self):
        before=now()
        result=subprocess.run([str(SDK),'-c',
            'import json;from arm_clock import now,details;print(json.dumps(dict(at=now(),clock=details())))'],
            cwd=ROOT,check=True,capture_output=True,text=True,timeout=10,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        after=now();value=json.loads(result.stdout)
        self.assertLessEqual(before,value['at']);self.assertLessEqual(value['at'],after)
        self.assertEqual(value['clock']['id'],CLOCK_ID)
        self.assertEqual(value['clock']['implementation'],details()['implementation'])
        self.assertLessEqual(value['clock']['resolution_seconds'],.001)


if __name__=='__main__':unittest.main()
