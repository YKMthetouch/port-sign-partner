import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_fixture import fixture
from prepare_training import prepare


class ConditionalTrainingTests(unittest.TestCase):
    def test_conditional_source_cannot_silently_become_training_ready(self):
        motion = fixture()
        motion['source']['retarget_method'] = 'Provided robot-space recording; conditional GMR layout interpretation, no new retarget'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'reference.json'
            path.write_text(json.dumps(motion))
            result = prepare(path, directory)
        self.assertTrue(result['source_interpretation_conditional'])
        self.assertFalse(result['training_ready'])
        self.assertFalse(result['training_started'])
        self.assertFalse(result['robot_execution_allowed'])
        self.assertTrue(any('source mapping' in reason for reason in result['blockers']))


if __name__ == '__main__': unittest.main()
