"""Sensor restart must not replace a facade that still owns any worker."""
from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from test_desk_runtime import FakeBridge, fast_session


class Source:
    def __init__(self, **state):
        self.value={"running":False,"thread_alive":False,"worker_alive":False,**state}
    def snapshot(self):return deepcopy(self.value)


class Monitor:
    def __init__(self, source=None, **state):
        self.source=source
        self.value={"running":False,"thread_alive":False,"warning":{},**state}
    def start(self):self.value.update(running=True,thread_alive=True)
    def snapshot(self):return deepcopy(self.value)
    def stop(self,timeout=2):
        self.value.update(running=False,thread_alive=False)
        if self.source:self.source.value.update(running=False,thread_alive=False,worker_alive=False)
        return self.snapshot()
    def frame(self):return None


class SensorRestartOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',FakeBridge).start()
        patch('desk_runtime.Session',fast_session).start()
        FakeBridge.instances=[]
        self.runtime=DeskRuntime(run_dir=self.temp.name)
        self.addCleanup(self.runtime.close)

    def start(self):
        return self.runtime.action({'action':'sensor_start','mode':'mock',
                                    'session_id':self.runtime.snapshot()['session_id']})

    def test_stopped_flag_does_not_hide_monitor_thread_still_stopping(self):
        previous=Monitor(Source(),running=False,thread_alive=True)
        with self.runtime._lock:self.runtime._sensors=previous
        epoch=self.runtime._sensor_epoch
        with patch('sensor_source.G1SensorSource') as factory, self.assertRaises(ValueError):self.start()
        factory.assert_not_called()
        self.assertIs(self.runtime._sensors,previous)
        self.assertEqual(self.runtime._sensor_epoch,epoch)

    def test_native_source_process_reader_or_running_ownership_prevents_restart(self):
        for key in ('worker_alive','thread_alive','running'):
            with self.subTest(key=key):
                previous=Monitor(Source(**{key:True}),running=False,thread_alive=False)
                with self.runtime._lock:self.runtime._sensors=previous
                with patch('sensor_source.G1SensorSource') as factory, self.assertRaises(ValueError):self.start()
                factory.assert_not_called()
                self.assertIs(self.runtime._sensors,previous)
        self.assertEqual(FakeBridge.instances[0].requests,[])

    def test_restart_is_possible_after_every_previous_worker_has_exited(self):
        previous=Monitor(Source())
        new_source=Source();new_monitor=Monitor(new_source)
        with self.runtime._lock:self.runtime._sensors=previous
        with patch('sensor_source.G1SensorSource',return_value=new_source) as source_factory, \
             patch('surroundings_monitor.SurroundingsMonitor',return_value=new_monitor) as monitor_factory:
            self.start()
        source_factory.assert_called_once()
        monitor_factory.assert_called_once_with(new_source)
        self.assertIs(self.runtime._sensors,new_monitor)
        self.assertTrue(new_monitor.snapshot()['running'])
        self.assertEqual(FakeBridge.instances[0].requests,[])


if __name__=='__main__':unittest.main()
