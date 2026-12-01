"""Read-only RAM sensor relay sent over SSH stdin; not installed on the robot.

Uses existing cv2/rclpy only. No driver launch, install, parameter change,
application control publisher, robot-control API or disk recording. ROS node
discovery/framework parameter-event entities still exist. Python 3.8 compatible.
"""
import base64
import ipaddress
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import uuid

MAX_JPEG = 1024 * 1024
MAX_POINTS = 512
MAX_CLOUD_BYTES = 8 * 1024 * 1024
MAX_LINE = 2 * 1024 * 1024
DIAGNOSTIC_NAME = re.compile(r'lidar|livox|slam|perception|unilidar', re.I)


def _diagnostic_text(value, limit=512):
    value=str(value)
    return value[:limit] if not any(ord(c)<32 for c in value) else '<invalid-text>'


def _read_prefix(path, limit):
    with open(path,'rb') as stream:
        return stream.read(limit)


def _ros_environment(raw):
    """Return only three non-secret ROS routing values, never other environ."""
    rules={'ROS_DOMAIN_ID':r'[0-9]{1,3}', 'RMW_IMPLEMENTATION':r'rmw_[A-Za-z0-9_]{1,64}',
           'ROS_LOCALHOST_ONLY':r'[01]'}
    result={}
    for item in raw.split(b'\0'):
        key,separator,value=item.partition(b'=')
        name=key.decode('ascii',errors='ignore')
        if separator and name in rules:
            text=value.decode('ascii',errors='replace')
            result[name]=text if re.fullmatch(rules[name],text) else '<unrecognized-value>'
    return result


def _udp_address(raw, ipv6=False):
    host,port=raw.split(':')
    if ipv6:
        if len(host)!=32:raise ValueError('invalid_ipv6_length')
        packed=b''.join(int(host[i:i+8],16).to_bytes(4,'little') for i in range(0,32,8))
        address=str(ipaddress.IPv6Address(packed))
    else:
        if len(host)!=8:raise ValueError('invalid_ipv4_length')
        address=str(ipaddress.IPv4Address(int(host,16).to_bytes(4,'little')))
    return {'address':address,'port':int(port,16)}


def collect_system_diagnostics(proc_root='/proc', service_roots=None, directory_roots=None,
                               clock=time.monotonic, ip_runner=None):
    """One bounded read-only inventory. No file contents beyond selected proc data.

    Isolated from camera/ROS threads. Process arguments are never opened. Only
    ROS routing environment keys are retained; arbitrary environment values,
    command lines, service contents and directory contents are not reported.
    """
    started=clock();deadline=started+4
    result={'status':'complete','related_processes':[],'udp_56xxx':[],
            'service_paths':[],'related_directory_paths':[],'interfaces':[],
            'errors':[],'limits':{'processes_scanned':512,'related_processes':24,
                'proc_file_bytes':65536,'udp_entries':32,'service_entries_per_directory':512,
                'directories_scanned':160,'directory_entries_scanned':4096,
                'directory_depth':4,'related_directories':40,'interfaces':32,
                'ip_timeout_seconds':2,'collection_budget_seconds':4}}
    def note(kind,error):
        if len(result['errors'])<12:result['errors'].append(kind+':'+type(error).__name__)
    def due():return clock()<deadline
    scanned=0
    try:
        with os.scandir(proc_root) as entries:
            for entry in entries:
                if not due() or scanned>=512 or len(result['related_processes'])>=24:break
                if not entry.name.isdigit():continue
                scanned+=1
                try:
                    comm=_read_prefix(os.path.join(entry.path,'comm'),256).decode('utf-8',errors='replace').strip()
                    try:exe=os.readlink(os.path.join(entry.path,'exe'))
                    except OSError:exe=''
                    if not DIAGNOSTIC_NAME.search(comm+' '+os.path.basename(exe)):continue
                    process={'pid':int(entry.name),'comm':_diagnostic_text(comm,80),
                             'executable':_diagnostic_text(exe),'ros_environment':{}}
                    try:process['ros_environment']=_ros_environment(_read_prefix(os.path.join(entry.path,'environ'),65536))
                    except OSError as error:process['environment_error']=type(error).__name__
                    result['related_processes'].append(process)
                except OSError:continue
    except OSError as error:note('process_inventory',error)
    result['processes_scanned']=scanned
    for name in ('udp','udp6'):
        if not due():break
        try:
            data=_read_prefix(os.path.join(proc_root,'net',name),65536).decode('ascii',errors='replace')
            for line in data.splitlines()[1:513]:
                if not due() or len(result['udp_56xxx'])>=32:break
                columns=line.split()
                try:
                    local=_udp_address(columns[1],name=='udp6')
                    if not 56000<=local['port']<=56999:continue
                    remote=_udp_address(columns[2],name=='udp6')
                    result['udp_56xxx'].append({'family':name,'local':local,'remote':remote})
                except (ValueError,IndexError):continue
        except OSError as error:note(name,error)
    for directory in service_roots or ('/etc/systemd/system','/lib/systemd/system','/usr/lib/systemd/system'):
        if not due():break
        try:
            with os.scandir(directory) as entries:
                for count,entry in enumerate(entries):
                    if count>=512 or not due() or len(result['service_paths'])>=40:break
                    if entry.name.endswith('.service') and DIAGNOSTIC_NAME.search(entry.name):
                        result['service_paths'].append(_diagnostic_text(entry.path))
        except OSError as error:note('service_inventory',error)
    pending=[(path,0) for path in (directory_roots or ('/home/unitree','/opt'))]
    directory_count=entry_count=0
    while pending and due() and directory_count<160 and entry_count<4096 and len(result['related_directory_paths'])<40:
        directory,depth=pending.pop(0);directory_count+=1
        try:
            with os.scandir(directory) as entries:
                for count,entry in enumerate(entries):
                    if count>=256 or entry_count>=4096 or not due():break
                    entry_count+=1
                    if entry.name.startswith('.') or not entry.is_dir(follow_symlinks=False):continue
                    if DIAGNOSTIC_NAME.search(entry.name):
                        result['related_directory_paths'].append(_diagnostic_text(entry.path))
                        if len(result['related_directory_paths'])>=40:break
                    if depth<3 and len(pending)<160:pending.append((entry.path,depth+1))
        except OSError:continue
    result['directories_scanned']=directory_count
    if due():
        try:
            run=ip_runner or subprocess.run
            response=run(['ip','-j','address'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         timeout=min(2.,max(.1,deadline-clock())),check=False,shell=False)
            if response.returncode!=0:raise RuntimeError('ip_inventory_unavailable')
            if not isinstance(response.stdout,bytes) or len(response.stdout)>65536:raise ValueError('ip_output_limit')
            rows=json.loads(response.stdout.decode('utf-8'))
            if not isinstance(rows,list):raise ValueError('ip_output_shape')
            for row in rows[:32]:
                addresses=[]
                for info in row.get('addr_info',[])[:8]:
                    try:
                        address=ipaddress.ip_address(info['local']);prefix=info['prefixlen']
                        if type(prefix) is not int or not 0<=prefix<=address.max_prefixlen:continue
                        addresses.append({'address':str(address),'prefix_length':prefix})
                    except (ValueError,KeyError):continue
                result['interfaces'].append({'name':_diagnostic_text(row.get('ifname',''),64),
                    'state':_diagnostic_text(row.get('operstate',''),24),'addresses':addresses})
        except Exception as error:note('ip_inventory',error)
    else:result['status']='budget_reached'
    result['elapsed_ms']=round((clock()-started)*1000,1)
    return result


def inspect_cloud_publishers(node, requested):
    """ROS graph reads only. Reader-only topics cannot satisfy acquisition."""
    entries=node.get_topic_names_and_types()[:512]
    unused,available,unused_error=choose_cloud_topic(entries,requested)
    available=available[:256]
    ordered=sorted(available,key=lambda name:(name!=requested,name))[:32]
    endpoints=[];active=[]
    for name in ordered:
        item={'topic':name,'publishers':None,'subscribers':None}
        try:
            item['publishers']=int(node.count_publishers(name))
            item['subscribers']=int(node.count_subscribers(name))
            if item['publishers']>0:active.append((name,['sensor_msgs/msg/PointCloud2']))
        except Exception as error:item['error']=type(error).__name__
        endpoints.append(item)
    selected,unused,error=choose_cloud_topic(active,requested)
    if selected is None and requested is not None and available and not active:
        error='no_pointcloud_publisher_discovered'
    return selected,available,error,endpoints


def decode_cloud(message):
    fields = {}
    width, height = message.width, message.height
    step, row_step = message.point_step, message.row_step
    if any(type(x) is not int or x < 0 for x in (width, height, step, row_step)):
        raise ValueError('bad_cloud_dimensions')
    total = width * height
    if not 0 < total <= 500000 or not 12 <= step <= 256 or row_step < width * step:
        raise ValueError('bad_cloud_layout')
    if not 0 < len(message.data) <= MAX_CLOUD_BYTES or height * row_step > len(message.data):
        raise ValueError('bad_cloud_size')
    for field in message.fields:
        if field.name in ('x', 'y', 'z'):
            if field.name in fields or field.datatype not in (7, 8) or field.count != 1:
                raise ValueError('bad_xyz_field')
            size = 4 if field.datatype == 7 else 8
            if type(field.offset) is not int or not 0 <= field.offset <= step - size:
                raise ValueError('bad_xyz_offset')
            fields[field.name] = (field.offset, 'f' if size == 4 else 'd')
    if set(fields) != {'x', 'y', 'z'}:
        raise ValueError('xyz_missing')
    raw = bytes(message.data)
    endian = '>' if message.is_bigendian else '<'
    stride = max(1, math.ceil(total / MAX_POINTS))
    points = []
    for index in range(0, total, stride):
        offset = index // width * row_step + index % width * step
        point = [struct.unpack_from(endian + fields[axis][1], raw, offset + fields[axis][0])[0]
                 for axis in ('x', 'y', 'z')]
        if all(math.isfinite(value) and abs(value) <= 1000 for value in point):
            points.append([round(value, 4) for value in point])
    frame = message.header.frame_id
    if type(frame) is not str or len(frame) > 128 or any(ord(c) < 32 for c in frame):
        raise ValueError('bad_cloud_frame')
    return dict(points=points, total_points=total, sampled_points=len(points), frame_id=frame,
                units='m', frame_transform_applied=False, downsample_stride=stride)


def choose_cloud_topic(entries, requested):
    """Select only a discovered PointCloud2; custom Livox messages are not guessed."""
    clouds = sorted(name for name, kinds in entries if 'sensor_msgs/msg/PointCloud2' in kinds)
    if requested is None:
        return None, clouds, 'lidar_subscription_disabled'
    if requested != 'auto':
        return (requested, clouds, None) if requested in clouds else (None, clouds, 'requested_pointcloud2_not_discovered')
    candidates = [name for name in clouds if re.match(r'^/(?:livox|lidar|utlidar)(?:/|_)', name)]
    if len(candidates) == 1:
        return candidates[0], clouds, None
    return None, clouds, 'ambiguous_or_missing_lidar_topic'


def main():
    line = sys.stdin.buffer.readline(8193)
    if len(line) > 8192:
        raise ValueError('configuration_too_large')
    config = json.loads(line)
    if set(config) != {'device', 'fps', 'lidar_topic', 'expected_uid', 'session_seconds'}:
        raise ValueError('unexpected_remote_configuration')
    if not re.fullmatch(r'/dev/video[0-9]{1,2}', config['device']):
        raise ValueError('invalid_video_device')
    if type(config['fps']) not in (int, float) or not 2 <= config['fps'] <= 5:
        raise ValueError('invalid_fps')
    if config['lidar_topic'] not in (None, 'auto') and not re.fullmatch(r'/[A-Za-z0-9_/]{1,127}', config['lidar_topic']):
        raise ValueError('invalid_lidar_topic')
    if type(config['expected_uid']) is not int or not 1000 <= config['expected_uid'] <= 65535:
        raise ValueError('invalid_uid_requirement')
    if type(config['session_seconds']) is not int or not 5 <= config['session_seconds'] <= 3600:
        raise ValueError('invalid_session_duration')
    if os.geteuid() != config['expected_uid'] or os.geteuid() == 0:
        raise ValueError('unexpected_or_root_remote_uid')
    stop = threading.Event()
    lock = threading.Lock()
    clock = {'heartbeat': time.monotonic(), 'nonce': None}
    session = uuid.uuid4().hex
    camera = {'state': 'starting', 'sample_sequence': 0, 'sample_at': None, 'jpeg_b64': None,
              'width': 0, 'height': 0, 'error': None, 'device': config['device']}
    lidar = {'state': 'waiting' if config['lidar_topic'] else 'unavailable', 'sample_sequence': 0,
             'sample_at': None, 'points': [], 'total_points': 0, 'sampled_points': 0, 'frame_id': '',
             'units': 'm', 'frame_transform_applied': False, 'topic': None, 'topic_verified': False,
             'discovered_pointcloud2_topics': [], 'error': None, 'sensor_kind_verified': False,
             'diagnostics':{'system':{'status':'pending'},'pointcloud_endpoints':[],
                            'discovery_retries':0,'discovery_interval_seconds':1.}}

    def emit(record):
        encoded = json.dumps(record, allow_nan=False, separators=(',', ':'))
        if len(encoded.encode('utf-8')) > MAX_LINE:
            raise ValueError('output_limit')
        sys.stdout.write(encoded + '\n');sys.stdout.flush()

    def control():
        try:
            while not stop.is_set():
                line = sys.stdin.buffer.readline(4097)
                if not line or len(line) > 4096:
                    break
                request = json.loads(line)
                if request == {'action': 'stop'}:
                    break
                if (set(request) != {'action', 'nonce'} or request['action'] != 'heartbeat'
                        or type(request['nonce']) is not str or not re.fullmatch(r'[a-f0-9]{32}', request['nonce'])):
                    break
                with lock:clock.update(heartbeat=time.monotonic(), nonce=request['nonce'])
        except Exception:
            pass
        stop.set()

    def lease_watchdog():
        started = time.monotonic()
        while not stop.wait(.2):
            with lock:last = clock['heartbeat']
            if time.monotonic() - last > 3 or time.monotonic() - started > config['session_seconds']:
                stop.set()
        # Bound cleanup even when a camera driver read or stdout is blocked.
        time.sleep(1)
        os._exit(0)

    def camera_loop():
        cap = None
        try:
            import cv2
            cap = cv2.VideoCapture(config['device'], cv2.CAP_V4L2)
            if not cap.isOpened():raise RuntimeError('camera_open_failed')
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            last_encode = 0
            while not stop.is_set():
                ok, frame = cap.read()
                captured = time.monotonic()
                if not ok or frame is None:raise RuntimeError('camera_read_failed')
                if captured-last_encode < 1/config['fps']:continue
                last_encode = captured
                height, width = frame.shape[:2]
                if not 0 < width*height <= 16000000:raise ValueError('camera_dimensions')
                scale = min(1, 640/width, 480/height)
                if scale < 1:frame=cv2.resize(frame,(max(1,round(width*scale)),max(1,round(height*scale))))
                ok, encoded = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,75])
                if not ok or not 4 < len(encoded) <= MAX_JPEG:raise ValueError('jpeg_limit')
                with lock:
                    camera.update(state='live', sample_sequence=camera['sample_sequence']+1, sample_at=captured,
                        jpeg_b64=base64.b64encode(bytes(encoded)).decode('ascii'), width=int(frame.shape[1]),
                        height=int(frame.shape[0]), error=None)
        except Exception as error:
            with lock:camera.update(state='unavailable', sample_at=None, jpeg_b64=None, error='camera_'+type(error).__name__)
        finally:
            if cap is not None:cap.release()

    def lidar_loop():
        if config['lidar_topic'] is None:
            with lock:lidar['error']='lidar_subscription_disabled'
            return
        node = None
        ros = None
        try:
            import rclpy as ros
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import PointCloud2
            ros.init(args=['--ros-args','--disable-rosout-logs','--disable-external-lib-logs','--log-level','fatal'])
            node=ros.create_node('g1_readonly_sensor_'+session[:8],enable_rosout=False,start_parameter_services=False)
            selected=None
            deadline=time.monotonic()+8
            next_discovery=0.
            attempts=0
            def on_cloud(message):
                try:
                    values=decode_cloud(message)
                    with lock:lidar.update(values,state='live',sample_sequence=lidar['sample_sequence']+1,
                        sample_at=time.monotonic(),topic=selected,topic_verified=True,error=None)
                except Exception as error:
                    with lock:lidar.update(state='unavailable',sample_at=None,points=[],error='cloud_'+type(error).__name__)
            subscriber=None
            while not stop.is_set():
                ros.spin_once(node,timeout_sec=.1)
                now=time.monotonic()
                if now<next_discovery:continue
                next_discovery=now+1.
                attempts+=1
                try:
                    candidate,available,error,endpoints=inspect_cloud_publishers(node,selected or config['lidar_topic'])
                except Exception as error:
                    with lock:
                        diagnostics=dict(lidar['diagnostics'])
                        diagnostics.update(graph_error=type(error).__name__,discovery_retries=attempts)
                        lidar['diagnostics']=diagnostics
                        if selected is None:lidar.update(state='unavailable',error='ros_graph_read_failed')
                    continue
                with lock:
                    diagnostics=dict(lidar['diagnostics'])
                    diagnostics.update(pointcloud_endpoints=endpoints,discovery_retries=attempts,graph_error=None)
                    lidar['diagnostics']=diagnostics
                    lidar['discovered_pointcloud2_topics']=available
                    if selected is None:
                        lidar.update(state='waiting' if now<deadline else 'unavailable',error=error)
                if selected is None and candidate is not None:
                    selected=candidate
                    subscriber=node.create_subscription(PointCloud2,selected,on_cloud,qos_profile_sensor_data)
                    with lock:lidar.update(topic=selected,state='waiting',error=None)
        except Exception as error:
            with lock:lidar.update(state='unavailable',sample_at=None,points=[],error='ros2_'+type(error).__name__)
        finally:
            if node is not None:node.destroy_node()
            if ros is not None and ros.ok():ros.shutdown()

    def diagnostic_loop():
        try:system=collect_system_diagnostics()
        except Exception as error:system={'status':'error','error':type(error).__name__}
        with lock:
            diagnostics=dict(lidar['diagnostics'])
            diagnostics['system']=system
            lidar['diagnostics']=diagnostics

    threading.Thread(target=control,daemon=True).start()
    threading.Thread(target=lease_watchdog,daemon=True).start()
    setups=[f'/opt/ros/{d}/setup.bash' for d in ('foxy','galactic','humble','iron','jazzy','kilted')
            if os.path.isfile(f'/opt/ros/{d}/setup.bash')]
    emit(dict(type='remote_ready',version=1,session=session,uid=os.geteuid(),read_only=True,motion_commands_sent=False,
              ros_distro=os.environ.get('ROS_DISTRO'),available_ros_setups=setups,files_written=False))
    threading.Thread(target=camera_loop,daemon=True).start()
    threading.Thread(target=lidar_loop,daemon=True).start()
    threading.Thread(target=diagnostic_loop,daemon=True).start()
    sequence=0
    try:
        while not stop.is_set():
            before=time.monotonic()
            with lock:
                c,l=dict(camera),dict(lidar);nonce=clock['nonce']
            for stream in (c,l):
                at=stream.pop('sample_at')
                stream['age_seconds_remote']=None if at is None else max(0,before-at)
                if at is not None and before-at>2:stream['state']='stale'
            if c['state']!='live':c['jpeg_b64']=None
            sequence+=1
            emit(dict(type='remote_frame',version=1,session=session,sequence=sequence,heartbeat_nonce=nonce,
                      read_only=True,motion_commands_sent=False,camera=c,lidar=l))
            stop.wait(max(0,1/config['fps']-(time.monotonic()-before)))
    finally:stop.set()


if __name__=='__main__':
    try:main()
    except Exception as error:
        # Class-only diagnostics: neither credentials nor captured data are logged.
        print(json.dumps(dict(type='remote_fatal',version=1,error=type(error).__name__,read_only=True,motion_commands_sent=False)),flush=True)
        raise SystemExit(1)
