"""Pure point parsing plus a local fixture process; never starts live DDS."""
import ast
from copy import deepcopy
import math
from pathlib import Path
import struct
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from g1_sensor_worker import decode_pointcloud, mock_packet, validate_sensor_config
from sensor_source import G1SensorSource, SDK_PYTHON


def cloud(points, *, big=False, width=None, padding=0):
    width = width or len(points)
    height = len(points) // width
    raw = bytearray()
    for row in range(height):
        for point in points[row * width:(row + 1) * width]:
            raw.extend(struct.pack((">" if big else "<") + "fff", *point))
        raw.extend(b"\0" * padding)
    return SimpleNamespace(width=width, height=height, point_step=12, row_step=12 * width + padding,
                           data=raw, is_bigendian=big,
                           fields=[SimpleNamespace(name=axis, offset=i * 4, datatype=7, count=1)
                                   for i, axis in enumerate(("x", "y", "z"))],
                           header=SimpleNamespace(frame_id="sensor_native_frame"))


class PointCloudTests(unittest.TestCase):
    def test_xyz_endianness_and_organized_row_padding(self):
        expected = [[1, 2, 3], [-1, 0, .5], [4, 5, 6], [7, 8, 9]]
        for big in (False, True):
            with self.subTest(big=big):
                result = decode_pointcloud(cloud(expected, big=big, width=2, padding=8))
                self.assertEqual(result["points"], expected)
                self.assertEqual(result["frame_id"], "sensor_native_frame")
                self.assertFalse(result["frame_transform_applied"])
                self.assertEqual(result["units"], "m")

    def test_display_is_bounded_and_nonfinite_points_are_filtered(self):
        result = decode_pointcloud(cloud([[index / 100, 1, 2] for index in range(3000)]))
        self.assertLessEqual(len(result["points"]), 512)
        self.assertEqual(result["total_points"], 3000)
        invalid = decode_pointcloud(cloud([[math.nan, 1, 2], [math.inf, 1, 2], [1, 2, 3]]))
        self.assertEqual(invalid["points"], [[1, 2, 3]])

    def test_bad_layout_or_payload_is_rejected(self):
        for alteration in ("truncate", "dimensions", "datatype", "field", "duplicate"):
            with self.subTest(alteration=alteration):
                value = cloud([[1, 2, 3]])
                if alteration == "truncate": value.data = value.data[:-1]
                elif alteration == "dimensions": value.row_step = 1
                elif alteration == "datatype": value.fields[0].datatype = 2
                elif alteration == "field": value.fields.pop()
                else: value.fields.append(value.fields[0])
                with self.assertRaises(ValueError):
                    decode_pointcloud(value)


class SensorContractTests(unittest.TestCase):
    def test_explicit_live_interface_and_cloud_only_topic_validation_without_starting(self):
        for kwargs in ({"mode": "live"}, {"mode": "live", "interface_address": "127.0.0.1"},
                       {"mode": "mock", "interface_address": "192.168.123.99"},
                       {"lidar_topic": "rt/lowcmd"}, {"lidar_topic": "rt/utlidar/switch"}, {"fps": 10}):
            with self.subTest(kwargs=kwargs), patch("sensor_source.subprocess.Popen") as spawn:
                with self.assertRaises(ValueError):
                    G1SensorSource(**kwargs)
                spawn.assert_not_called()
        self.assertEqual(validate_sensor_config("live", "192.168.123.99")["interface_address"], "192.168.123.99")

    def test_snapshot_age_does_not_make_old_frames_live_and_frames_are_not_in_snapshot(self):
        now = [time.monotonic()]
        source = G1SensorSource(clock=lambda: now[0])
        packet = mock_packet(1)
        now[0] = packet["camera"]["captured_at"]
        source._state["running"] = True
        source._accept_packet(packet)
        self.assertTrue(source.frame().startswith(b"\xff\xd8"))
        self.assertNotIn("jpeg_b64", source.snapshot()["camera"])
        self.assertEqual(source.snapshot()["lidar"]["state"], "mock")
        self.assertFalse(source.snapshot()["lidar"]["topic_verified"])
        now[0] += 2.1
        self.assertIsNone(source.frame())
        self.assertTrue(source.snapshot()["camera"]["stale"])
        self.assertEqual(source.snapshot()["camera"]["state"], "stale")
        self.assertGreater(source.snapshot()["lidar"]["age_seconds"], 2)

    def test_provenance_finite_points_limits_and_repeated_packets_are_rejected(self):
        packet = mock_packet(1)
        source = G1SensorSource()
        source._accept_packet(packet)
        with self.assertRaises(ValueError):
            source._accept_packet(packet)
        for alteration in ("source", "live", "topic", "nonfinite", "too_many", "image"):
            with self.subTest(alteration=alteration):
                value = deepcopy(packet)
                value["sequence"] = 2
                if alteration == "source": value["source"] = "live_sdk"
                elif alteration == "live": value["camera"]["state"] = "live"
                elif alteration == "topic": value["lidar"]["topic_verified"] = True
                elif alteration == "nonfinite": value["lidar"]["points"][0][0] = math.nan
                elif alteration == "too_many": value["lidar"]["points"] = [[0, 0, 0]] * 513
                else: value["camera"]["jpeg_b64"] = "not base64"
                with self.assertRaises(ValueError):
                    source._accept_packet(value)

    def test_worker_imports_only_video_and_sensor_sdk_paths(self):
        source = (Path(__file__).resolve().parents[1] / "g1_sensor_worker.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
        self.assertIn("unitree_sdk2py.go2.video.video_client", imports)
        self.assertFalse(any(".arm" in name or ".audio" in name or ".loco" in name for name in imports))
        self.assertNotIn("ChannelPublisher(", source)
        self.assertNotIn("rt/lowcmd", source)
        self.assertNotIn("rt/utlidar/switch", source)

    @unittest.skipUnless(SDK_PYTHON.is_file(), "SDK Python environment unavailable")
    def test_fixture_worker_streams_without_dds_and_closes(self):
        source = G1SensorSource(mode="mock", fps=5)
        try:
            source.start()
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                state = source.poll()
                if state["sequence"] >= 2 or state["state"] == "error":
                    break
                time.sleep(.025)
            self.assertEqual(state["state"], "streaming", state)
            self.assertEqual(state["source"], "mock_fixture")
            self.assertFalse(state["motion_commands_sent"])
            self.assertEqual(state["camera"]["state"], "mock")
            self.assertEqual(state["lidar"]["state"], "mock")
            self.assertFalse(state["lidar"]["topic_verified"])
            self.assertIsNotNone(source.frame())
        finally:
            stopped = source.stop()
        self.assertFalse(stopped["worker_alive"])
        self.assertFalse(stopped["thread_alive"])
        self.assertIsNone(source.frame())


if __name__ == "__main__":
    unittest.main()
