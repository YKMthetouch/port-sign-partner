"""Execute our adapter overrides against small base-class doubles, not dimOS.

No Agent, LLM, native framework or network is started. These checks cover only
the local allowlist/redaction boundary; full framework compatibility is pending.
"""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_dimos_observer.connection import EXPECTED_TOOLS
from g1_dimos_observer.http_boundary import reject_redirect


class BaseAgent:
    returned_tools = []
    request_error = None

    def __init__(self, **kwargs):
        self._http_client = SimpleNamespace(trust_env=True, hooks={"response": []})
        self._mcp_url = None

    @classmethod
    def blueprint(cls):
        return SimpleNamespace(global_config=lambda **_: SimpleNamespace(kind="test-blueprint"))

    def _fetch_tools(self, *args, **kwargs):
        return self.returned_tools

    def _mcp_request(self, *args, **kwargs):
        if self.request_error:
            raise self.request_error
        return {"result": {}}


class BlueprintBoundaryTests(unittest.TestCase):
    def setUp(self):
        fake_agent = ModuleType("dimos.agents.agent")
        fake_agent.Agent = BaseAgent
        fake_agent.AgentConfig = object
        fake_pydantic = ModuleType("pydantic")
        fake_pydantic.Field = lambda **kwargs: kwargs
        with patch.dict(sys.modules, {"dimos": ModuleType("dimos"),
                "dimos.agents": ModuleType("dimos.agents"), "dimos.agents.agent": fake_agent,
                "pydantic": fake_pydantic}):
            spec = importlib.util.spec_from_file_location("g1_dimos_observer._boundary_test",
                                                        ROOT / "src/g1_dimos_observer/blueprint.py")
            self.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.module)
        self.agent = self.module.DeskObserverAgent()

    def test_only_exact_four_tool_contract_is_accepted(self):
        for names, allowed in ((list(EXPECTED_TOOLS), True),
                               ([*EXPECTED_TOOLS, "task_accept"], False),
                               ([*EXPECTED_TOOLS, "propose_port_task"], False),
                               (["get_handsign_state"], False)):
            self.agent.returned_tools = [SimpleNamespace(name=name) for name in names]
            if allowed:
                self.assertEqual(len(self.agent._fetch_tools()), 4)
            else:
                with self.assertRaisesRegex(RuntimeError, "unexpected tools"):
                    self.agent._fetch_tools()

    def test_raw_transport_errors_and_proxy_inheritance_are_blocked(self):
        self.assertFalse(self.agent._http_client.trust_env)
        self.assertIn(reject_redirect, self.agent._http_client.hooks["response"])
        self.agent.request_error = ValueError("http://127.0.0.1:8767/mcp/private-capability")
        with self.assertRaises(RuntimeError) as caught:
            self.agent._mcp_request("tools/list")
        self.assertNotIn("private-capability", str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)

    def test_private_url_is_loaded_only_on_worker_request(self):
        self.agent.config = SimpleNamespace(connection_file=Path("private.local.json"))
        with patch.object(self.module, "load_connection", return_value={"mcp_server_url":"http://127.0.0.1:8767/mcp/test"}) as loader:
            self.assertIsNone(self.agent._mcp_url)
            self.assertEqual(self.agent._server_url(), "http://127.0.0.1:8767/mcp/test")
            self.agent._server_url()
            loader.assert_called_once_with(self.agent.config.connection_file)


if __name__ == "__main__":
    unittest.main()
