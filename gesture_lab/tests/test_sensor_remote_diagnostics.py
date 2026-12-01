"""Local fixtures only; never reads real /proc or starts ip/ROS/devices."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import g1_sensor_remote as remote


class RemoteDiagnosticsTests(unittest.TestCase):
    def test_environment_keeps_only_three_routing_values_and_rejects_arbitrary_values(self):
        raw=b'PASSWORD=secret\0ROS_DOMAIN_ID=7\0RMW_IMPLEMENTATION=rmw_cyclonedds_cpp\0ROS_LOCALHOST_ONLY=0\0TOKEN=hidden\0'
        self.assertEqual(remote._ros_environment(raw),{'ROS_DOMAIN_ID':'7','RMW_IMPLEMENTATION':'rmw_cyclonedds_cpp','ROS_LOCALHOST_ONLY':'0'})
        invalid=remote._ros_environment(b'ROS_DOMAIN_ID=private-token\0RMW_IMPLEMENTATION=secret\0')
        self.assertNotIn('private-token',json.dumps(invalid));self.assertNotIn('secret',json.dumps(invalid))

    def test_bounded_inventory_reports_names_ports_and_addresses_without_secret_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proc=root/'proc';proc.mkdir();(proc/'net').mkdir()
            for pid,comm in [('10','livox_driver'),('11','ordinary_process')]:
                place=proc/pid;place.mkdir();(place/'comm').write_text(comm)
                (place/'environ').write_bytes(b'PASSWORD=secret\0ROS_DOMAIN_ID=3\0')
                (place/'cmdline').write_text('never-read-this-secret-command-line')
            (proc/'net/udp').write_text('header\n1: 0100007F:DB60 00000000:0000 07\n2: 0100007F:0016 00000000:0000 07\n')
            (proc/'net/udp6').write_text('header\n1: 00000000000000000000000001000000:DB61 00000000000000000000000000000000:0000 07\n')
            services=root/'services';services.mkdir();(services/'lidar.service').write_text('secret-service-content')
            dirs=root/'dirs';dirs.mkdir();(dirs/'livox_driver').mkdir();(dirs/'other').mkdir()
            calls=[];reads=[];original=remote._read_prefix
            def read(path,limit):reads.append(str(path));return original(path,limit)
            def runner(argv,**kwargs):
                calls.append((argv,kwargs))
                return SimpleNamespace(returncode=0,stdout=b'[{"ifname":"eth0","operstate":"UP","address":"private-mac","addr_info":[{"local":"192.168.123.164","prefixlen":24}]}]')
            with patch.object(remote,'_read_prefix',side_effect=read):
                result=remote.collect_system_diagnostics(str(proc),[str(services)],[str(dirs)],ip_runner=runner)
            self.assertEqual(len(result['related_processes']),1)
            self.assertEqual(result['related_processes'][0]['ros_environment'],{'ROS_DOMAIN_ID':'3'})
            self.assertEqual([row['local']['port'] for row in result['udp_56xxx']],[56160,56161])
            self.assertEqual(result['udp_56xxx'][1]['local']['address'],'::1')
            self.assertTrue(result['service_paths'][0].endswith('lidar.service'))
            self.assertTrue(result['related_directory_paths'][0].endswith('livox_driver'))
            text=json.dumps(result)
            for value in ['secret','private-mac','ordinary_process','never-read']:
                self.assertNotIn(value,text)
            self.assertFalse(any(path.endswith(('cmdline','.service')) for path in reads))
            self.assertEqual(calls[0][0],['ip','-j','address'])
            self.assertIs(calls[0][1]['shell'],False)
            self.assertLessEqual(calls[0][1]['timeout'],2)

    def test_ip_failure_is_class_only_and_does_not_abort_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            def runner(*args,**kwargs):raise RuntimeError('secret message')
            result=remote.collect_system_diagnostics(directory,[directory],[directory],ip_runner=runner)
            self.assertIn('ip_inventory:RuntimeError',result['errors'])
            self.assertNotIn('secret',json.dumps(result))

    def test_reader_only_cloud_becomes_selectable_when_publisher_appears(self):
        class Node:
            publishers=0
            def get_topic_names_and_types(self):return [('/livox/lidar',['sensor_msgs/msg/PointCloud2'])]
            def count_publishers(self,name):return self.publishers
            def count_subscribers(self,name):return 2
        node=Node()
        selected,available,error,endpoints=remote.inspect_cloud_publishers(node,'auto')
        self.assertIsNone(selected);self.assertEqual(error,'no_pointcloud_publisher_discovered')
        self.assertEqual(endpoints[0]['subscribers'],2)
        node.publishers=1
        selected,available,error,endpoints=remote.inspect_cloud_publishers(node,'auto')
        self.assertEqual(selected,'/livox/lidar');self.assertIsNone(error)

    def test_cloud_selection_stays_explicit_and_ambiguous_active_topics_are_not_guessed(self):
        class Node:
            def get_topic_names_and_types(self):return [(name,['sensor_msgs/msg/PointCloud2']) for name in ['/livox/lidar','/lidar/cloud','/unitree/slam_mapping/points']]
            def count_publishers(self,name):return 1
            def count_subscribers(self,name):return 0
        node=Node()
        self.assertIsNone(remote.inspect_cloud_publishers(node,'auto')[0])
        self.assertEqual(remote.inspect_cloud_publishers(node,'/unitree/slam_mapping/points')[0],'/unitree/slam_mapping/points')


if __name__=='__main__':unittest.main()
