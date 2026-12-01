import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_tracking import checkpoint_score

class SelectionTests(unittest.TestCase):
    def report(self,rmse,completed=True,warnings=0):
        return {'position_rmse_rad':rmse,'all_clips_completed':completed,
                'episodes':[{'completed':completed,'numerical_warnings':warnings}]}
    def test_short_failed_low_error_does_not_beat_complete_rollout(self):
        self.assertLess(checkpoint_score(self.report(.1)),checkpoint_score(self.report(.001,False)))
        self.assertLess(checkpoint_score(self.report(.1)),checkpoint_score(self.report(.001,True,1)))
    def test_completed_rollouts_are_ranked_by_error(self):
        self.assertLess(checkpoint_score(self.report(.02)),checkpoint_score(self.report(.03)))

if __name__=='__main__':unittest.main()
