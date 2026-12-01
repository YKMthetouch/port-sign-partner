from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import desk
import motion_training_status as status


class StatusProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'active.json'

    def write(self,value):
        self.path.write_text(json.dumps(value),encoding='utf-8')
        return status.read_training_status(self.path)

    def fixture(self):
        value = status.empty_status()
        value.update(status='running',objective='Track recorded motion',algorithm='PPO',run_id='test',
                     updated_at_utc='2026-11-28T09:00:00Z',training_performed=True)
        value['progress'].update(completed_updates=3,planned_updates=10,environment_steps=512,elapsed_seconds=1.5)
        value['evaluation']['metrics']=[{'name':'error','value':-.2,'unit':'rad'}]
        return value

    def test_missing_status_has_complete_not_started_schema(self):
        value = status.read_training_status(self.path)
        self.assertEqual(value['status'],'not_started')
        self.assertFalse(value['robot_execution_allowed'])
        self.assertEqual(status.project_status(value),value)

    def test_projection_discards_unknown_fields_and_forces_no_robot_execution(self):
        value = self.fixture(); value['secret_token']='do-not-expose'; value['robot_execution_allowed']=True
        value['simulation']['private']='hidden'; value['evaluation']['metrics'][0]['secret']='hidden'
        value['artifacts']=[{'name':'policy','kind':'checkpoint','path':'runs/test/policy.pt','secret':'hidden'}]
        result = self.write(value)
        self.assertEqual(result['status'],'running'); self.assertTrue(result['training_performed'])
        self.assertFalse(result['robot_execution_allowed'])
        self.assertNotIn('secret',json.dumps(result)); self.assertNotIn('private',json.dumps(result))
        self.assertEqual(result['evaluation']['metrics'][0]['value'],-.2)

    def test_bad_json_duplicate_keys_and_nonfinite_are_fixed_errors(self):
        for raw in (b'{broken secret-token', b'{"format":"a","format":"b"}', b'{"value":NaN}',b'\xff'):
            self.path.write_bytes(raw)
            result=status.read_training_status(self.path)
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['error_code'],'status_invalid')
            self.assertNotIn('secret-token',json.dumps(result))

    def test_invalid_timestamp_bool_counts_and_oversize_fields_fail_closed(self):
        cases=[]
        a=self.fixture();a['updated_at_utc']='2026-11-28T09:00:00';cases.append(a)
        a=self.fixture();a['updated_at_utc']='2026-11-28T09:00:00+0900';cases.append(a)
        a=self.fixture();a['progress']['completed_updates']=True;cases.append(a)
        a=self.fixture();a['progress']['environment_steps']=2**60;cases.append(a)
        a=self.fixture();a['simulation']['gravity_enabled']='yes';cases.append(a)
        a=self.fixture();a['objective']='x'*2001;cases.append(a)
        a=self.fixture();a['status']='robot_ready';cases.append(a)
        for value in cases:
            self.assertEqual(self.write(value)['status'],'failed')
        self.path.write_bytes(b'x'*(status.MAX_BYTES+1))
        self.assertEqual(status.read_training_status(self.path)['error_code'],'status_too_large')

    def test_completed_does_not_invent_training_or_evaluation_success(self):
        value=status.empty_status();value['status']='completed'
        result=self.write(value)
        self.assertFalse(result['training_performed'])
        self.assertEqual(result['evaluation']['status'],'not_run')


class StatusHTTPTests(unittest.TestCase):
    def setUp(self):
        self.reader=patch.object(desk,'read_training_status',return_value=status.empty_status()).start()
        self.addCleanup(patch.stopall)
        self.runtime=unittest.mock.Mock()
        self.server=desk.DeskServer(self.runtime,0)
        self.thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.01})
        self.thread.start()
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown();self.server.server_close();self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def request(self,method='GET',headers=None):
        client=HTTPConnection('127.0.0.1',self.server.server_port,timeout=3)
        try:
            client.request(method,'/api/motion-training',headers=headers or {})
            response=client.getresponse()
            return response.status,dict(response.getheaders()),json.loads(response.read())
        finally:client.close()

    def test_read_only_status_keeps_existing_no_store_headers(self):
        code,headers,value=self.request()
        self.assertEqual(code,200);self.assertEqual(headers['Cache-Control'],'no-store')
        self.assertEqual(value['status'],'not_started');self.reader.assert_called_once_with()
        self.runtime.assert_not_called()
        self.assertEqual(self.runtime.method_calls,[])

    def test_cross_origin_host_or_fetch_site_is_rejected_before_read(self):
        for headers in ({'Host':'attacker.invalid'},{'Origin':'https://attacker.invalid'},{'Sec-Fetch-Site':'cross-site'}):
            self.assertEqual(self.request(headers=headers)[0],403)
        self.reader.assert_not_called()

    def test_training_panel_uses_the_selected_hardware_profile(self):
        self.runtime.arm_profile='g1_23_arms10'
        self.assertEqual(self.request()[0],200)
        self.reader.assert_called_once_with(profile='g1_23_arms10')

    def test_post_cannot_start_training_or_read_status(self):
        self.assertEqual(self.request('POST')[0],404)
        self.reader.assert_not_called();self.assertEqual(self.runtime.method_calls,[])


if __name__=='__main__':unittest.main()
