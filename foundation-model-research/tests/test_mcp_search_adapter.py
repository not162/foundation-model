import unittest

from scripts.mcp_search_adapter import MCPSearchAdapter, MCPSearchUnavailable


class MCPSearchAdapterTests(unittest.TestCase):
    def test_search_is_disabled_when_mcp_command_is_not_configured(self):
        adapter = None
        try:
            adapter = MCPSearchAdapter(command="")
        except MCPSearchUnavailable as error:
            self.assertIn("MCP_SEARCH_COMMAND", str(error))
        self.assertIsNone(adapter)

    def test_query_is_not_external_inference(self):
        with self.assertRaises(ValueError):
            MCPSearchAdapter(command="nothing").search(" ", 10)


if __name__ == "__main__":
    unittest.main()
