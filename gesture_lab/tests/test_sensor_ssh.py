"""Offline SSH protocol tests: all transports injected; no live connection."""
import ast
import base64
from copy import deepcopy
import io
import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from g1_sensor_remote import choose_cloud_topic, decode_cloud
from g1_sensor_ssh_worker import (load_config, validate_ssh_config, create_client,
                                  remote_command, RemotePacketNormalizer, SSHRelay)
from sensor_source import G1SensorSource, SSH_PYTHON

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'integrations/g1_sensor_ssh/config.example.json'
SESSION = '1' * 32


def ready():
    return dict(type='remote_ready', version=1, session=SESSION, uid=1000,
                read_only=True, motion_commands_sent=False, files_written=False,
                available_ros_setups=['/opt/ros/foxy/setup.bash'])


def packet(sequence=1, sample=1, nonce=None, age=.1):
    return dict(type='remote_frame', version=1, session=SESSION, sequence=sequence,
                read_only=True, motion_commands_sent=False, heartbeat_nonce=nonce,
                camera=dict(state='live', sample_sequence=sample, age_seconds_remote=age,
                            width=2, height=2, jpeg_b64=base64.b64encode(b'\xff\xd8abc\xff\xd9').decode()),
                lidar=dict(state='live', sample_sequence=sample, age_seconds_remote=age,
                           points=[[1., 2., 3.]], total_points=1, sampled_points=1, frame_id='livox_frame',
                           units='m', frame_transform_applied=False, topic='/livox/lidar',
                           topic_verified=True, sensor_kind_verified=False,
                           discovered_pointcloud2_topics=['/livox/lidar']))


def cloud(points, *, big=False, width=None, padding=0):
    width = width or len(points)
    raw = bytearray()
    for offset in range(0, len(points), width):
        for point in points[offset:offset+width]:
            raw.extend(struct.pack(('>' if big else '<')+'fff', *point))
        raw.extend(b'\0' * padding)
    return SimpleNamespace(width=width, height=len(points)//width, point_step=12,
        row_step=width*12+padding, data=raw, is_bigendian=big,
        fields=[SimpleNamespace(name=name, offset=i*4, datatype=7, count=1)
                for i,name in enumerate(('x','y','z'))], header=SimpleNamespace(frame_id='raw_livox'))


class ConfigAuthTests(unittest.TestCase):
    def test_config_resolves_existing_task_key_without_secret(self):
        config=load_config(CONFIG)
        self.assertEqual(Path(config['known_hosts']), (ROOT/'notes/g1_connection/known_hosts').resolve())
        self.assertTrue(Path(config['known_hosts']).is_file())
        self.assertEqual(config['password_env'], 'G1_SENSOR_SSH_PASSWORD')
        self.assertNotIn('password',config)

    def test_bad_host_user_paths_and_code_injection_rejected(self):
        for name,value in [('host','8.8.8.8'),('host','127.0.0.1'),('username','root'),
                           ('port',2222),('ros_setup','/opt/ros/foxy/setup.bash; touch /tmp/x'),
                           ('device','/dev/video4; exit'),('password_env','USER_PASSWORD'),
                           ('fps',math.nan),('session_seconds',3601),('expected_uid',0)]:
            with self.subTest(name=name,value=value):
                config=load_config(CONFIG);config[name]=value
                with self.assertRaises(ValueError):validate_ssh_config(config)
        with self.assertRaises(ValueError):remote_command(10,'/tmp/unsafe.sh')
        self.assertIn('PYTHONDONTWRITEBYTECODE=1',remote_command(100))
        self.assertNotIn('sudo',remote_command(100,'/opt/ros/humble/setup.bash'))

    def fake_client(self, *, known=True, fail=False):
        class Client:
            closed=False
            connected=False
            def load_host_keys(self,path):self.path=path
            def get_host_keys(self):return SimpleNamespace(lookup=lambda host: {'key':'fixture'} if known else None)
            def set_missing_host_key_policy(self,policy):self.policy=policy
            def connect(self,**kwargs):
                self.connected=True;self.kwargs=kwargs
                if fail:raise RuntimeError('fixture auth failure')
            def close(self):self.closed=True
        return Client()

    def test_known_key_strict_policy_explicit_auth_no_key_scan(self):
        client=self.fake_client();policy=object()
        result=create_client(load_config(CONFIG), environ={'G1_SENSOR_SSH_PASSWORD':'synthetic-secret'},
                             client_factory=lambda:client,reject_policy_factory=lambda:policy)
        self.assertIs(result,client);self.assertIs(client.policy,policy)
        self.assertFalse(client.kwargs['allow_agent']);self.assertFalse(client.kwargs['look_for_keys'])
        self.assertEqual(client.kwargs['password'],'synthetic-secret')
        self.assertNotIn('synthetic-secret',remote_command(100))
        client.close()

    def test_missing_auth_unknown_host_and_auth_failure_never_bypass(self):
        client=self.fake_client()
        with self.assertRaisesRegex(ValueError,'environment_missing'):
            create_client(load_config(CONFIG),environ={},client_factory=lambda:client,reject_policy_factory=object)
        self.assertFalse(client.connected)
        for known,fail in ((False,False),(True,True)):
            client=self.fake_client(known=known,fail=fail)
            with self.assertRaises((ValueError,RuntimeError)):
                create_client(load_config(CONFIG),environ={'G1_SENSOR_SSH_PASSWORD':'fixture'},
                              client_factory=lambda:client,reject_policy_factory=object)
            self.assertTrue(client.closed)
            self.assertEqual(client.connected,known)

    def test_real_paramiko_missing_credentials_fails_before_network(self):
        with patch('socket.socket',side_effect=AssertionError('network forbidden')):
            with self.assertRaisesRegex(ValueError,'environment_missing'):
                create_client(load_config(CONFIG),environ={})


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.now=[100.]
        self.normal=RemotePacketNormalizer(1000,lambda:self.now[0])
        self.normal.accept(ready())
        self.nonce=self.normal.heartbeat()['nonce']

    def test_clock_conversion_is_conservative_and_not_robot_epoch(self):
        self.now[0]=100.2
        result=self.normal.accept(packet(nonce=self.nonce,age=.3))
        self.assertAlmostEqual(result['camera']['captured_at'],99.7)
        self.assertAlmostEqual(result['lidar']['received_at'],99.7)
        self.assertEqual(result['source'],'live_ssh')
        self.assertTrue(result['camera']['freshness_verified'])

    def test_duplicate_sample_does_not_refresh_even_after_heartbeat_failure(self):
        self.now[0]=100.1
        original=self.normal.accept(packet(nonce=self.nonce))['camera']['captured_at']
        self.now[0]=101.5
        delayed=self.normal.accept(packet(2,nonce=self.nonce,age=0))
        self.assertEqual(delayed['camera']['state'],'stale')
        self.assertIsNone(delayed['camera']['jpeg_b64'])
        self.nonce=self.normal.heartbeat()['nonce'];self.now[0]=102.3
        recovered=self.normal.accept(packet(3,nonce=self.nonce,age=0))
        self.assertEqual(recovered['camera']['captured_at'],original)
        self.assertEqual(recovered['camera']['state'],'stale')

    def test_unknown_nonce_missing_sample_and_negative_age_fail_closed(self):
        result=self.normal.accept(packet(nonce='unknown'))
        self.assertEqual(result['camera']['state'],'stale')
        self.assertIsNone(result['camera']['captured_at'])
        with self.assertRaises(ValueError):self.normal.accept(packet(2,nonce=self.nonce,age=-1))

    def test_session_packet_order_identity_and_nonfinite_rejected(self):
        self.normal.accept(packet(nonce=self.nonce))
        for mutate in (lambda p:p.update(sequence=1),lambda p:p.update(session='2'*32),
                       lambda p:p.update(motion_commands_sent=True),
                       lambda p:p['camera'].update(age_seconds_remote=math.nan),
                       lambda p:p['camera'].update(sample_sequence=0)):
            value=packet(2,nonce=self.nonce);mutate(value)
            with self.assertRaises(ValueError):self.normal.accept(value)
        value=ready();value['uid']=0
        with self.assertRaises(ValueError):RemotePacketNormalizer(1000).accept(value)

    def test_live_adapter_preserves_provenance_staleness_and_no_image_in_json(self):
        source=G1SensorSource(mode='live',interface_address='192.168.123.99',transport='ssh',
                              ssh_config_path=CONFIG,clock=lambda:self.now[0])
        source._state['running']=True
        self.now[0]=100.1
        source._accept_packet(self.normal.accept(packet(nonce=self.nonce)))
        self.assertEqual(source.snapshot()['source'],'live_ssh')
        self.assertIsNotNone(source.frame())
        self.assertNotIn('jpeg_b64',source.snapshot()['camera'])
        self.now[0]=103
        self.assertIsNone(source.frame())
        self.assertEqual(source.snapshot()['lidar']['state'],'stale')
        wrong=packet(2);wrong['source']='mock_fixture'
        with self.assertRaises(ValueError):source._accept_packet(wrong)


class RosCloudTests(unittest.TestCase):
    def test_endian_row_padding_native_frame_and_finite_filter(self):
        expected=[[1,2,3],[-1,0,.5],[4,5,6],[7,8,9]]
        for big in (True,False):
            result=decode_cloud(cloud(expected,big=big,width=2,padding=8))
            self.assertEqual(result['points'],expected)
            self.assertFalse(result['frame_transform_applied'])
            self.assertEqual(result['frame_id'],'raw_livox')
        self.assertEqual(decode_cloud(cloud([[math.nan,0,0],[1,2,3]]))['points'],[[1,2,3]])

    def test_cloud_bound_and_malformed_layout(self):
        self.assertLessEqual(len(decode_cloud(cloud([[1,2,3]]*3000))['points']),512)
        for alteration in ('short','step','field','duplicate','frame'):
            value=cloud([[1,2,3]])
            if alteration=='short':value.data=value.data[:-1]
            elif alteration=='step':value.point_step=1
            elif alteration=='field':value.fields.pop()
            elif alteration=='duplicate':value.fields.append(value.fields[0])
            else:value.header.frame_id='bad\nframe'
            with self.assertRaises(ValueError):decode_cloud(value)

    def test_topic_is_discovered_not_guessed_and_custom_livox_is_not_cloud(self):
        topics=[('/livox/lidar',['sensor_msgs/msg/PointCloud2'])]
        self.assertEqual(choose_cloud_topic(topics,'auto')[0],'/livox/lidar')
        self.assertIsNone(choose_cloud_topic(topics+[('/utlidar/cloud',['sensor_msgs/msg/PointCloud2'])],'auto')[0])
        self.assertIsNone(choose_cloud_topic([('/livox/lidar',['livox_ros_driver2/msg/CustomMsg'])],'auto')[0])
        self.assertIsNone(choose_cloud_topic(topics,'/missing')[0])
        self.assertIsNone(choose_cloud_topic(topics,None)[0])


class OfflineRelayTests(unittest.TestCase):
    def test_remote_main_runs_in_memory_with_synthetic_camera_and_no_network(self):
        # Exercise the actual remote loop, controls, age reporting and cleanup.
        # This child is Windows/local and replaces cv2 and UID explicitly; none
        # of its frames or identity attests to G1 capture or authentication.
        bootstrap = r'''
import importlib.util,sys,types,time,socket
def no_network(*a,**k):raise AssertionError('test forbids networking')
socket.socket=no_network
cv=types.ModuleType('cv2')
class Capture:
    def __init__(self,*a):pass
    def isOpened(self):return True
    def set(self,*a):return True
    def read(self):time.sleep(.03);return True,types.SimpleNamespace(shape=(2,2,3))
    def release(self):pass
cv.VideoCapture=Capture
cv.VideoWriter_fourcc=lambda *a:0
cv.imencode=lambda *a:(True,b'\xff\xd8synthetic\xff\xd9')
for name in ['CAP_V4L2','CAP_PROP_FOURCC','CAP_PROP_FRAME_WIDTH','CAP_PROP_FRAME_HEIGHT','CAP_PROP_FPS','CAP_PROP_BUFFERSIZE','IMWRITE_JPEG_QUALITY']:setattr(cv,name,0)
sys.modules['cv2']=cv
sys.modules['rclpy']=None
spec=importlib.util.spec_from_file_location('offline_remote_under_test',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.os.geteuid=lambda:1000
module.collect_system_diagnostics=lambda:{'status':'offline-fixture'}
module.main()
'''
        process=subprocess.Popen([sys.executable,'-u','-c',bootstrap,str(ROOT/'gesture_lab/g1_sensor_remote.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        records=queue.Queue()
        def reader():
            for line in process.stdout:records.put(json.loads(line))
        thread=threading.Thread(target=reader,daemon=True);thread.start()
        configuration=dict(device='/dev/video4',fps=3,lidar_topic='auto',expected_uid=1000,session_seconds=5)
        try:
            process.stdin.write((json.dumps(configuration)+'\n'+json.dumps({'action':'heartbeat','nonce':'a'*32})+'\n').encode());process.stdin.flush()
            self.assertEqual(records.get(timeout=3)['type'],'remote_ready')
            seen=None;deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                item=records.get(timeout=2)
                if item['camera']['state']=='live':seen=item;break
            self.assertIsNotNone(seen)
            self.assertEqual(seen['heartbeat_nonce'],'a'*32)
            self.assertGreaterEqual(seen['camera']['sample_sequence'],1)
            self.assertLess(seen['camera']['age_seconds_remote'],1)
            self.assertEqual(seen['lidar']['state'],'unavailable')
            self.assertFalse(seen['motion_commands_sent'])
            process.stdin.write(b'{"action":"stop"}\n');process.stdin.flush()
            self.assertEqual(process.wait(timeout=3),0)
        finally:
            if process.poll() is None:process.kill();process.wait(timeout=3)
            thread.join(timeout=1)
            for stream in (process.stdin,process.stdout,process.stderr):stream.close()

    def test_injected_ssh_channel_passes_only_program_and_bounded_config_then_closes(self):
        quit_event=threading.Event()
        class Channel:
            sent=False
            closed=False
            def recv_stderr_ready(self):return False
            def recv_ready(self):return not self.sent
            def recv(self,size):
                self.sent=True
                nonce=list(relay.normalizer.nonces)[-1]
                return (json.dumps(ready())+'\n'+json.dumps(packet(nonce=nonce))+'\n').encode()
            def exit_status_ready(self):return False
            def close(self):self.closed=True
        channel=Channel()
        class Client:
            closed=False
            stdin=io.BytesIO()
            def exec_command(self,command,**kwargs):
                self.command,self.kwargs=command,kwargs
                return self.stdin,SimpleNamespace(channel=channel),None
            def close(self):self.closed=True
        client=Client()
        relay=SSHRelay(load_config(CONFIG),quit_event,client_factory=lambda config:client)
        try:
            output=relay.records()
            self.assertEqual(next(output)['type'],'ready')
            record=next(output)
            self.assertEqual(record['camera']['state'],'live')
            self.assertFalse(record['motion_commands_sent'])
        finally:relay.close()
        self.assertTrue(channel.closed);self.assertTrue(client.closed)
        self.assertFalse(relay._heartbeat_thread.is_alive())
        self.assertFalse(client.kwargs['get_pty'])
        transmitted=client.stdin.getvalue()
        self.assertIn(b'"expected_uid": 1000',transmitted)
        self.assertIn(b'"action":"stop"',transmitted)
        self.assertNotIn(b'G1_SENSOR_SSH_PASSWORD',transmitted)
        self.assertNotIn('unitree_sdk',client.command)

    def test_remote_program_has_no_write_or_robot_control_calls(self):
        code=(ROOT/'gesture_lab/g1_sensor_remote.py').read_text(encoding='utf-8')
        tree=ast.parse(code)
        calls={node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
        self.assertFalse(calls.intersection({'create_publisher','call_async','set_parameters','imwrite','save','write_text','write_bytes'}))
        imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertFalse(any(x and 'unitree' in x for x in imports))
        # The sole approved child command is read-only interface discovery.
        runs=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
              and isinstance(node.func,ast.Name) and node.func.id=='run']
        self.assertEqual(len(runs),1)
        self.assertEqual(ast.literal_eval(runs[0].args[0]),['ip','-j','address'])
        self.assertIs(ast.literal_eval(next(k.value for k in runs[0].keywords if k.arg=='shell')),False)
        self.assertFalse(calls.intersection({'Popen','system','check_call','check_output'}))
        self.assertNotIn('os.system',code)

    @unittest.skipUnless(SSH_PYTHON.is_file(),'Isolated SSH Python not installed')
    def test_actual_worker_missing_auth_fails_before_ssh_and_stops(self):
        # No credentials => create_client rejects before importing/network connect.
        with patch.dict(os.environ,{},clear=False):
            os.environ.pop('G1_SENSOR_SSH_PASSWORD',None)
            source=G1SensorSource(mode='live',interface_address='192.168.123.99',transport='ssh',ssh_config_path=CONFIG)
            try:
                source.start();deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    state=source.poll()
                    if state['state']=='error':break
                    time.sleep(.01)
                self.assertEqual(state['state'],'error',state)
                self.assertEqual(state['error'],'ssh_sensor_ValueError')
                self.assertFalse(state['transport_ready'])
                self.assertIsNone(source.frame())
            finally:stopped=source.stop()
            self.assertFalse(stopped['worker_alive']);self.assertFalse(stopped['thread_alive'])


if __name__=='__main__':unittest.main()
