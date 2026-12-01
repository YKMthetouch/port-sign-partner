"""Route a single worker's correlated replies without adding an RPC queue.

The underlying bridge still admits one request at a time. Each workflow sees
only its own responses, so an idle legacy session cannot consume custom replies.
Runtime calls this object serially under its existing lock.
"""
from collections import defaultdict,deque

class BridgeRouter:
    def __init__(self,bridge):
        self.bridge=bridge;self._owners={};self._responses=defaultdict(deque)
    def endpoint(self,name):return _Endpoint(self,name)
    def poll(self,name):
        for response in self.bridge.poll():
            owner=self._owners.pop(response.get('request_id'),None)
            if owner is not None:self._responses[owner].append(response)
        values=list(self._responses[name]);self._responses[name].clear();return values

class _Endpoint:
    def __init__(self,router,name):self.router=router;self.name=name
    def snapshot(self):return self.router.bridge.snapshot()
    def submit(self,request):
        identity=request['request_id']
        if identity in self.router._owners:raise ValueError('Duplicate in-flight request identity')
        self.router._owners[identity]=self.name
        try:return self.router.bridge.submit(request)
        except BaseException:
            self.router._owners.pop(identity,None);raise
    def poll(self):return self.router.poll(self.name)
    def close(self,*args,**kwargs):return self.router.bridge.close(*args,**kwargs)
