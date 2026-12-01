"""Strict-host-key, read-only G1 RAM camera/ROS2 relay. Explicit live use only.

No automatic host-key enrollment, remote file writes, installs or robot SDK.
Credentials are supplied through one dedicated environment variable or an
explicit existing key file; they never appear in arguments or JSON records.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict
from copy import deepcopy
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
PASSWORD_ENV = 'G1_SENSOR_SSH_PASSWORD'
MAX_LINE = 2 * 1024 * 1024
MAX_RTT = 1.0
STALE_SECONDS = 2.0
ROS_SETUP = re.compile(r'/opt/ros/(?:foxy|galactic|humble|iron|jazzy|kilted)/setup\.bash\Z')
CONFIG_FIELDS = {'version','host','port','username','known_hosts','key_file','password_env',
                 'device','fps','lidar_topic','ros_setup','expected_uid','session_seconds'}


def validate_ssh_config(value, *, base_dir=None):
    if not isinstance(value,dict) or set(value)!=CONFIG_FIELDS or type(value['version']) is not int or value['version']!=1:
        raise ValueError('ssh_configuration_schema_invalid')
    result=deepcopy(value)
    address=ipaddress.IPv4Address(value['host'])
    if not address.is_private or address.is_loopback or address.is_unspecified or address.is_multicast:
        raise ValueError('ssh_private_wired_host_required')
    result['host']=str(address)
    if type(value['port']) is not int or value['port']!=22:raise ValueError('ssh_port_must_be_22')
    if (type(value['username']) is not str or value['username']=='root'
            or not re.fullmatch(r'[a-z_][a-z0-9_-]{0,31}',value['username'])):
        raise ValueError('ssh_nonroot_username_required')
    if value['password_env'] not in (None,PASSWORD_ENV):raise ValueError('dedicated_password_environment_required')
    if not value['password_env'] and not value['key_file']:raise ValueError('explicit_authentication_required')
    for field in ('known_hosts','key_file'):
        name=value[field]
        if field=='key_file' and name is None:continue
        if type(name) is not str or not name or len(name)>4096 or '\0' in name:raise ValueError('invalid_local_authentication_path')
        path=Path(name).expanduser()
        if not path.is_absolute():path=Path(base_dir or ROOT)/path
        result[field]=str(path.resolve())
    if not re.fullmatch(r'/dev/video[0-9]{1,2}',str(value['device'])):raise ValueError('invalid_camera_device')
    if type(value['fps']) not in (int,float) or not math.isfinite(value['fps']) or not 2<=value['fps']<=5:
        raise ValueError('sensor_fps_must_be_2_to_5')
    if value['lidar_topic'] not in (None,'auto') and (type(value['lidar_topic']) is not str
            or not re.fullmatch(r'/[A-Za-z0-9_/]{1,127}',value['lidar_topic'])):
        raise ValueError('invalid_ros_topic')
    if value['ros_setup'] is not None and (type(value['ros_setup']) is not str or not ROS_SETUP.fullmatch(value['ros_setup'])):
        raise ValueError('existing_standard_ros_setup_required')
    if type(value['expected_uid']) is not int or not 1000<=value['expected_uid']<=65535:raise ValueError('nonroot_uid_required')
    if type(value['session_seconds']) is not int or not 5<=value['session_seconds']<=3600:raise ValueError('invalid_sensor_session_duration')
    return result


def load_config(path):
    path=Path(path).resolve()
    if not path.is_file() or path.stat().st_size>16384:raise ValueError('sensor_ssh_config_missing_or_excessive')
    return validate_ssh_config(json.loads(path.read_text(encoding='utf-8-sig')),base_dir=path.parent)


def remote_command(code_size, ros_setup=None):
    if type(code_size) is not int or not 1<=code_size<=128000:raise ValueError('invalid_remote_program_size')
    if ros_setup is not None and (type(ros_setup) is not str or not ROS_SETUP.fullmatch(ros_setup)):
        raise ValueError('invalid_ros_setup')
    bootstrap='import sys; exec(compile(sys.stdin.buffer.read(int(sys.argv[1])), "<g1-readonly-sensors>", "exec"))'
    body=('test -r '+shlex.quote(ros_setup)+' && . '+shlex.quote(ros_setup)+' >/dev/null 2>&1 || exit 73; ') if ros_setup else ''
    body+='exec env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -u -c '+shlex.quote(bootstrap)+' '+str(code_size)
    return '/bin/bash --noprofile --norc -c '+shlex.quote(body)


def create_client(config, *, environ=None, client_factory=None, reject_policy_factory=None):
    """Authentication is explicit and host keys must already contain this host."""
    config=validate_ssh_config(config)
    known=Path(config['known_hosts'])
    if not known.is_file() or known.stat().st_size>1024*1024:raise ValueError('known_hosts_missing_or_excessive')
    if config['key_file'] is not None and not Path(config['key_file']).is_file():raise ValueError('ssh_key_file_missing')
    environ=os.environ if environ is None else environ
    password=environ.get(PASSWORD_ENV) if config['password_env'] else None
    if config['password_env'] and (type(password) is not str or not password or len(password)>4096):
        raise ValueError('sensor_ssh_password_environment_missing')
    if client_factory is None or reject_policy_factory is None:
        import paramiko
        client_factory=paramiko.SSHClient if client_factory is None else client_factory
        reject_policy_factory=paramiko.RejectPolicy if reject_policy_factory is None else reject_policy_factory
    client=client_factory()
    try:
        client.load_host_keys(str(known))
        if client.get_host_keys().lookup(config['host']) is None:raise ValueError('host_not_in_pinned_known_hosts')
        client.set_missing_host_key_policy(reject_policy_factory())
        client.connect(hostname=config['host'],port=22,username=config['username'],password=password,
                       key_filename=config['key_file'],allow_agent=False,look_for_keys=False,
                       timeout=5,banner_timeout=5,auth_timeout=8,channel_timeout=5)
        return client
    except BaseException:
        client.close()
        raise


class RemotePacketNormalizer:
    """Conservative PC-clock timestamp conversion, bounded by heartbeat RTT.

    No assumption relates robot and PC monotonic clocks. Repeated image/cloud
    sample IDs never refresh their last accepted local timestamp. RTT is an
    upper bound, not a measurement of one-way network latency.
    """
    def __init__(self,expected_uid,clock=time.monotonic):
        self.expected_uid,self.clock=expected_uid,clock
        self.session=None;self.sequence=0;self.nonces=OrderedDict();self.samples={}
        self.lock=threading.Lock()

    def heartbeat(self):
        nonce=uuid.uuid4().hex
        with self.lock:
            self.nonces[nonce]=self.clock()
            while len(self.nonces)>32:self.nonces.popitem(last=False)
        return {'action':'heartbeat','nonce':nonce}

    def accept(self,packet):
        now=self.clock()
        if (not isinstance(packet,dict) or type(packet.get('version')) is not int or packet['version']!=1
                or packet.get('read_only') is not True or packet.get('motion_commands_sent') is not False):
            raise ValueError('remote_readonly_protocol_invalid')
        if packet.get('type')=='remote_fatal':raise RuntimeError('remote_sensor_program_failed')
        if packet.get('type')=='remote_ready':
            if self.session is not None or packet.get('uid')!=self.expected_uid or type(packet.get('uid')) is not int:
                raise ValueError('remote_identity_changed')
            if type(packet.get('session')) is not str or not re.fullmatch(r'[a-f0-9]{32}',packet['session']):
                raise ValueError('remote_session_invalid')
            if packet.get('files_written') is not False:raise ValueError('remote_file_contract_invalid')
            setups=packet.get('available_ros_setups',[])
            if not isinstance(setups,list) or len(setups)>6 or any(type(x) is not str or not ROS_SETUP.fullmatch(x) for x in setups):
                raise ValueError('remote_ros_setup_list_invalid')
            self.session=packet['session']
            return {'type':'ready','version':1,'source':'live_ssh','read_only':True,'motion_commands_sent':False,
                    'sensor_streams_verified':False,'remote_uid':packet['uid'],
                    'available_ros_setups':setups,'live_validation':'not_yet_verified_in_this_session'}
        if (packet.get('type')!='remote_frame' or self.session is None or packet.get('session')!=self.session
                or type(packet.get('sequence')) is not int or packet['sequence']<=self.sequence):
            raise ValueError('remote_session_or_sequence_invalid')
        with self.lock:sent=self.nonces.get(packet.get('heartbeat_nonce'))
        rtt=None if sent is None else now-sent
        timing_ok=rtt is not None and math.isfinite(rtt) and 0<=rtt<=MAX_RTT
        streams={}
        for name,stamp in (('camera','captured_at'),('lidar','received_at')):
            stream=deepcopy(packet.get(name))
            if not isinstance(stream,dict) or stream.get('state') not in {'starting','waiting','live','stale','unavailable'}:
                raise ValueError('remote_sensor_state_invalid')
            sequence=stream.pop('sample_sequence',None)
            if type(sequence) is not int or sequence<0:raise ValueError('invalid_sensor_sample_sequence')
            previous=self.samples.get(name)
            if previous and sequence<previous[0]:raise ValueError('sensor_sample_sequence_went_backwards')
            age=stream.pop('age_seconds_remote',None)
            if age is not None and (type(age) not in (int,float) or not math.isfinite(age) or age<0):
                raise ValueError('invalid_remote_sensor_age')
            at=None if age is None or not timing_ok else now-age-rtt
            if at is not None and at<0:raise ValueError('invalid_converted_sensor_time')
            if previous and previous[0]==sequence and previous[1] is not None:
                at=previous[1] if at is not None else None
            if stream['state']=='live' and (not timing_ok or at is None or sequence==0 or now-at>STALE_SECONDS):
                stream.update(state='stale',error='ssh_sensor_freshness_not_verified')
            if stream['state']!='live' and name=='camera':stream['jpeg_b64']=None
            if name=='lidar':
                topics=stream.get('discovered_pointcloud2_topics',[])
                if not isinstance(topics,list) or len(topics)>256 or any(type(x) is not str or len(x)>128 for x in topics):
                    raise ValueError('discovered_topic_list_invalid')
            stream.update({stamp:at,'sample_sequence':sequence,'timestamp_basis':'pc_receive_minus_remote_age_and_rtt_bound',
                           'transport_rtt_bound_seconds':rtt if timing_ok else None,'freshness_verified':bool(timing_ok and at is not None)})
            # A temporary heartbeat failure must not erase an older sample's
            # timestamp and let that same sample become fresh on recovery.
            remembered = previous[1] if previous and previous[0] == sequence and previous[1] is not None else at
            self.samples[name]=(sequence,remembered)
            streams[name]=stream
        self.sequence=packet['sequence']
        return dict(type='sensor_frame',version=1,source='live_ssh',sequence=self.sequence,at_monotonic=now,
                    read_only=True,motion_commands_sent=False,**streams)


class SSHRelay:
    def __init__(self,config,quit_event,*,clock=time.monotonic,client_factory=None):
        self.config=validate_ssh_config(config)
        self.quit=quit_event;self.clock=clock;self.client_factory=client_factory
        self.normalizer=RemotePacketNormalizer(config['expected_uid'],clock)
        self.client=self.channel=self.stdin=None
        self._heartbeat_thread=None;self._write_lock=threading.Lock()

    def _write(self,record):
        data=(json.dumps(record,separators=(',',':'))+'\n').encode()
        with self._write_lock:self.stdin.write(data);self.stdin.flush()

    def records(self):
        code=(ROOT/'g1_sensor_remote.py').read_bytes()
        self.client=(self.client_factory or create_client)(self.config)
        self.stdin,stdout,stderr=self.client.exec_command(remote_command(len(code),self.config['ros_setup']),
                                                        get_pty=False,timeout=5)
        self.channel=stdout.channel
        configuration={key:self.config[key] for key in ('device','fps','lidar_topic','expected_uid','session_seconds')}
        self.stdin.write(code);self.stdin.write((json.dumps(configuration)+'\n').encode());self.stdin.flush()
        self._write(self.normalizer.heartbeat())
        def keepalive():
            while not self.quit.wait(.4):
                try:self._write(self.normalizer.heartbeat())
                except Exception:self.quit.set();return
        self._heartbeat_thread=threading.Thread(target=keepalive,name='G1SensorSSHHeartbeat',daemon=True)
        self._heartbeat_thread.start()
        pending=bytearray();last_record=self.clock();started=last_record
        while not self.quit.is_set():
            if self.channel.recv_stderr_ready():self.channel.recv_stderr(4096)  # Never relay remote stderr verbatim.
            if self.channel.recv_ready():
                chunk=self.channel.recv(65536)
                if not chunk:break
                pending.extend(chunk)
                while b'\n' in pending:
                    line,_,remaining=pending.partition(b'\n');pending=bytearray(remaining)
                    if len(line)>MAX_LINE:raise ValueError('ssh_record_limit')
                    packet=json.loads(line.decode('utf-8'),parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite_remote_json')))
                    yield self.normalizer.accept(packet)
                    last_record=self.clock()
                if len(pending)>MAX_LINE:raise ValueError('ssh_record_limit')
            elif self.channel.exit_status_ready():
                raise RuntimeError('remote_sensor_process_ended')
            else:self.quit.wait(.01)
            if self.clock()-last_record>12 or self.clock()-started>self.config['session_seconds']+5:
                raise TimeoutError('ssh_sensor_stream_timeout')

    def close(self):
        self.quit.set()
        if self.stdin is not None:
            try:self._write({'action':'stop'})
            except Exception:pass
        if self.channel is not None:self.channel.close()
        if self.client is not None:self.client.close()
        if self._heartbeat_thread is not None:self._heartbeat_thread.join(timeout=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('live',),required=True)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    for stream in (sys.stdout,sys.stderr):stream.reconfigure(encoding='utf-8',errors='replace',line_buffering=True)
    quit_event=threading.Event();relay=None
    def send(record):
        sys.stdout.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');sys.stdout.flush()
    def control():
        # No BufferedReader lock may remain held by this daemon when a failed
        # SSH session exits while the application's stdin pipe is still open.
        try:os.read(sys.stdin.fileno(),4097)
        except OSError:pass
        quit_event.set()  # Only stop/EOF is meaningful; malformed input also stops.
    threading.Thread(target=control,name='G1SensorSSHStop',daemon=True).start()
    try:
        config=load_config(args.config)
        relay=SSHRelay(config,quit_event)
        if not quit_event.is_set():
            for record in relay.records():
                if quit_event.is_set():break
                send(record)
        return 0
    except Exception as error:
        # Do not expose exception text: authentication/OS libraries may include secrets.
        send({'type':'fatal','version':1,'source':'live_ssh','message':'ssh_sensor_'+type(error).__name__,
              'read_only':True,'motion_commands_sent':False})
        return 1
    finally:
        if relay is not None:relay.close()


if __name__=='__main__':raise SystemExit(main())
