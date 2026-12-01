import unittest

import cv2
import numpy as np

from g1_camera_check import decode_payload


class CameraPayloadTests(unittest.TestCase):
    def test_successful_rpc_requires_an_actual_image(self):
        with self.assertRaisesRegex(ValueError, "did not decode"):
            decode_payload(0, b"not an image")

    def test_failed_rpc_never_accepts_a_payload(self):
        with self.assertRaisesRegex(ValueError, "3104"):
            decode_payload(3104, b"anything")

    def test_decodes_sdk_byte_list_and_reports_original_bytes(self):
        original = np.zeros((3, 5, 3), dtype=np.uint8)
        original[:, :, 2] = 200
        ok, encoded = cv2.imencode(".png", original)
        self.assertTrue(ok)
        data, decoded = decode_payload(0, encoded.tolist())
        self.assertEqual(data, encoded.tobytes())
        np.testing.assert_array_equal(decoded, original)

    def test_empty_and_malformed_data_rejected(self):
        for value in ([], b"", [-1, 256], "not bytes", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode_payload(0, value)


if __name__ == "__main__":
    unittest.main()
