import json
from pathlib import Path
import tempfile
import unittest
from arm_telemetry import ArmTelemetryRecorder


class TelemetryTests(unittest.TestCase):
    def test_records_source_and_data_without_claiming_physical_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'telemetry.jsonl'
            recorder=ArmTelemetryRecorder(path,mode='mock',profile='g1_29_arms14')
            for i in range(100):recorder.record({'type':'accepted_output','frame':i,'weight':i/100})
            result=recorder.close()
            self.assertFalse(result['thread_alive']);self.assertEqual(result['dropped_records'],0)
            data=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(data[0]['mode'],'mock')
            self.assertFalse(data[0]['physical_motion_completed'])
            self.assertEqual([row['frame'] for row in data if 'frame' in row],list(range(100)))
            self.assertEqual(data[-1]['type'],'footer')
            with self.assertRaises(FileExistsError):ArmTelemetryRecorder(path,mode='mock',profile='g1_29_arms14')


if __name__=='__main__':unittest.main()
