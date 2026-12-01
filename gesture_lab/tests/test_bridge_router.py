import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge_router import BridgeRouter

class Bridge:
    def __init__(self):self.replies=[];self.pending=None;self.closed=False
    def snapshot(self):return {'ready':not self.closed,'busy':self.pending is not None}
    def submit(self,r):
        if self.pending:raise RuntimeError('busy')
        self.pending=r
    def reply(self):
        self.replies.append({'request_id':self.pending['request_id'],'status':'ok'});self.pending=None
    def poll(self):r,self.replies=self.replies,[];return r
    def close(self):self.closed=True

class RoutingTests(unittest.TestCase):
    def test_idle_legacy_cannot_consume_custom_reply(self):
        worker=Bridge();router=BridgeRouter(worker);legacy=router.endpoint('legacy');custom=router.endpoint('custom')
        custom.submit({'request_id':'custom-1'});worker.reply()
        self.assertEqual(legacy.poll(),[])
        self.assertEqual(custom.poll(),[{'request_id':'custom-1','status':'ok'}])
        self.assertEqual(custom.poll(),[])
    def test_global_busy_has_no_retry_queue(self):
        worker=Bridge();router=BridgeRouter(worker);a=router.endpoint('a');b=router.endpoint('b')
        a.submit({'request_id':'a'})
        with self.assertRaises(RuntimeError):b.submit({'request_id':'b'})
        self.assertNotIn('b',router._owners)
        worker.reply();self.assertEqual(b.poll(),[]);self.assertEqual(len(a.poll()),1)
        self.assertIsNone(worker.pending)
    def test_close_closes_shared_transport(self):
        worker=Bridge();endpoint=BridgeRouter(worker).endpoint('a');endpoint.close()
        self.assertFalse(endpoint.snapshot()['ready'])

if __name__=='__main__':unittest.main()
