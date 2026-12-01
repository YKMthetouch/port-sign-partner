import tempfile
import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock, patch

import app


class AppTests(unittest.TestCase):
    def test_missing_or_multiple_people_do_not_select_a_signaller(self):
        self.assertEqual(app.classify_result(SimpleNamespace(pose_landmarks=[])), ("UNKNOWN", 0.0))
        self.assertEqual(app.classify_result(SimpleNamespace(pose_landmarks=[[], []])), ("UNKNOWN", 0.0))

    def test_buffered_confirmations_are_discarded_but_quit_is_preserved(self):
        cv = SimpleNamespace(pollKey=Mock(side_effect=[ord("y"), ord("y"), ord("q"), -1]))
        self.assertEqual(app.drain_keys(cv), (True, True))
        self.assertEqual(cv.pollKey.call_count, 4)

    def test_model_initialization_failure_releases_camera(self):
        capture = Mock()
        capture.isOpened.return_value = True
        with tempfile.TemporaryDirectory() as directory:
            with (patch.object(app, "ROOT", Path(directory)),
                  patch("cv2.VideoCapture", return_value=capture),
                  patch("cv2.destroyAllWindows") as close_windows,
                  patch("runtime.make_landmarker", side_effect=RuntimeError("fixture model failure"))):
                with self.assertRaisesRegex(RuntimeError, "fixture model failure"):
                    app.run_camera(0, "lite", True)
        capture.release.assert_called_once()
        close_windows.assert_called_once()

    def test_synthetic_app_routes_proposals_and_cancellations_to_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(app, "ROOT", Path(directory)), contextlib.redirect_stdout(io.StringIO()):
                app.simulate()
            report = json.loads((Path(directory) / "runs/simulation.json").read_text(encoding="utf-8"))
        responses = [response for event in report["events"] for response in event["feedback_events"]]
        self.assertEqual([r["gesture_request"] for r in responses if r.get("gesture_request")], ["high wave"])
        self.assertEqual(report["feedback_state"]["state"], "timeout")
        self.assertTrue(all(not r["api_called"] and not r["physical_motion_completed"] for r in responses))

    def test_camera_quit_cancels_pending_and_current_feedback_is_rendered(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, object())
        model = MagicMock()
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(app, "ROOT", Path(directory)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for target, value in [
                ("cv2.VideoCapture", capture), ("runtime.make_landmarker", model),
                ("runtime.prepare_image", (object(), object())),
                ("app.classify_result", ("CALL", 0.95)),
                ("cv2.namedWindow", None), ("cv2.imshow", None),
                ("cv2.pollKey", -1), ("cv2.getWindowProperty", 1),
                ("cv2.destroyAllWindows", None),
            ]:
                stack.enter_context(patch(target, return_value=value))
            rendered = stack.enter_context(patch("app.render", return_value=object()))
            stack.enter_context(patch("cv2.waitKey", side_effect=[-1, -1, ord("q")]))
            stack.enter_context(patch("app.time.monotonic", side_effect=[0, 0, 0, .3, .3, .65, .65, .7]))
            app.run_camera(0, "lite", True)
            log = next((Path(directory) / "runs").glob("events-*.jsonl"))
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rendered.call_args.kwargs["feedback_snapshot"]["state"], "awaiting_confirmation")
        self.assertEqual([event["kind"] for event in events], ["proposal", "cancelled"])
        self.assertEqual(events[-1]["reason"], "app_closed")
        self.assertEqual(events[-1]["feedback_snapshot"]["state"], "cancelled")
        capture.release.assert_called_once()

    def _assert_camera_error_cancels(self, stage, error=None):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, object())
        model = MagicMock()
        gate = app.GestureGate()
        feedback = app.SimFeedbackAdapter()
        if stage == "read_false":
            capture.read.side_effect = [(True, object())] * 3 + [(False, None)]
        elif stage == "read_exception":
            capture.read.side_effect = [(True, object())] * 3 + [error]
        elif stage == "inference":
            model.__enter__.return_value.detect_for_video.side_effect = [object()] * 3 + [error]
        elif stage == "model_close":
            model.__exit__.side_effect = error

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(app, "ROOT", Path(directory)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for target, value in [
                ("app.GestureGate", gate), ("app.SimFeedbackAdapter", feedback),
                ("cv2.VideoCapture", capture), ("runtime.make_landmarker", model),
                ("runtime.prepare_image", (object(), object())),
                ("app.classify_result", ("CALL", 0.95)),
                ("cv2.namedWindow", None), ("cv2.imshow", None),
                ("cv2.pollKey", -1), ("cv2.getWindowProperty", 1),
            ]:
                stack.enter_context(patch(target, return_value=value))
            close_windows = stack.enter_context(patch("cv2.destroyAllWindows"))
            rendered = stack.enter_context(patch("app.render", return_value=object()))
            if stage == "render":
                rendered.side_effect = [object(), object(), error]
            stack.enter_context(patch("cv2.waitKey", side_effect=[-1, -1, ord("q") if stage == "model_close" else -1]))
            stack.enter_context(patch("app.time.monotonic", side_effect=[0, 0, 0, .3, .3, .65, .65, .7, .7, .8]))
            with self.assertRaises(type(error) if error is not None else RuntimeError) as raised:
                app.run_camera(0, "lite", True)
            if error is not None:
                self.assertIs(raised.exception, error)
            else:
                self.assertIn("frame could not be read", str(raised.exception))
            log = next((Path(directory) / "runs").glob("events-*.jsonl"))
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([event["kind"] for event in events], ["proposal", "cancelled"])
        self.assertEqual(events[-1]["reason"], "app_closed" if stage == "model_close" else "app_error")
        self.assertEqual(events[-1]["feedback_snapshot"]["state"], "cancelled")
        self.assertIsNone(gate.snapshot()["pending"])
        self.assertIsNone(feedback.snapshot()["pending"])
        self.assertIsNone(feedback.snapshot()["gesture_request"])
        self.assertEqual(feedback.snapshot()["command_queue_length"], 0)
        capture.release.assert_called_once()
        close_windows.assert_called_once()

    def test_camera_frame_read_failure_cancels_pending_before_reraising(self):
        self._assert_camera_error_cancels("read_false")

    def test_camera_inference_failure_cancels_pending_and_preserves_exception(self):
        self._assert_camera_error_cancels("inference", RuntimeError("fixture inference failure"))

    def test_camera_keyboard_interrupt_cancels_pending_and_preserves_interrupt(self):
        self._assert_camera_error_cancels("read_exception", KeyboardInterrupt())

    def test_camera_render_failure_preserves_proposal_and_cancellation_log(self):
        self._assert_camera_error_cancels("render", RuntimeError("fixture render failure"))

    def test_camera_model_close_error_does_not_cancel_normal_quit_twice(self):
        self._assert_camera_error_cancels("model_close", RuntimeError("fixture model close failure"))


if __name__ == "__main__":
    unittest.main()

