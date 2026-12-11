namespace AgentS.Core;

public static class CodexUsageCommand
{
    public static string[] Arguments(IEnumerable<string> accountOptions) =>
    [
        "app-server", "--listen", "stdio://", "-c", "mcp_servers={}", "-c", "web_search=\"disabled\"",
        "--disable", "shell_tool", "--disable", "hooks", "--disable", "apps", "--disable", "plugins",
        "--disable", "remote_plugin", "--disable", "multi_agent_v2", "--disable", "code_mode", "--disable", "request_permissions_tool",
        .. accountOptions,
    ];
}
