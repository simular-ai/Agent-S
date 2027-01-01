namespace AgentS.Core;

/// <summary>Native CLI authentication inside the WSL computer, in profiles owned by its guest user.</summary>
public static class SandboxAccount
{
    internal const string CodexOptions =
        """-c 'model_provider="openai"' -c 'forced_login_method="chatgpt"' -c 'cli_auth_credentials_store="file"'""";

    internal static string Profile(ModelProvider provider) => provider switch
    {
        ModelProvider.ClaudeAccount => """
            unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_BASE_URL ANTHROPIC_PROFILE
            unset ANTHROPIC_MODEL ANTHROPIC_SMALL_FAST_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL
            unset CLAUDE_CODE_OAUTH_TOKEN CLAUDE_CODE_OAUTH_REFRESH_TOKEN CLAUDE_CODE_OAUTH_SCOPES
            unset CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY CLAUDE_CODE_USE_GATEWAY
            export CLAUDE_CONFIG_DIR="$HOME/.agent-s/claude-account"
            umask 077
            mkdir -p -- "$CLAUDE_CONFIG_DIR" || exit 1
            """,
        ModelProvider.CodexAccount => """
            unset OPENAI_API_KEY CODEX_API_KEY CODEX_ACCESS_TOKEN OPENAI_BASE_URL CHATGPT_BASE_URL CODEX_OSS_BASE_URL AGENT_S_PROXY_KEY
            export CODEX_HOME="$HOME/.agent-s/codex-account"
            umask 077
            mkdir -p -- "$CODEX_HOME" || exit 1
            """,
        _ => throw new ArgumentOutOfRangeException(nameof(provider)),
    };

    public static string ClaudeUsageCommand =>
        Profile(ModelProvider.ClaudeAccount) + "\n" +
        "cd \"$CLAUDE_CONFIG_DIR\" || exit 1\n" +
        "TZ=UTC LC_ALL=C ENABLE_CLAUDEAI_MCP_SERVERS=false CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 CLAUDE_CODE_DISABLE_FILE_MENTIONS=1 " +
        "timeout --foreground 18s claude " + string.Join(' ', ClaudeUsageProbe.Arguments.Select(HarnessCommand.Quote));

    public static string CodexUsageCommand =>
        Profile(ModelProvider.CodexAccount) + "\n" +
        "cd \"$CODEX_HOME\" || exit 1\n" +
        "timeout --foreground 18s codex " + CodexOptions + " " +
        string.Join(' ', AgentS.Core.CodexUsageCommand.Arguments([]).Select(HarnessCommand.Quote));

    public static string StatusCommand(ModelProvider provider) => Profile(provider) + "\n" + (provider switch
    {
        ModelProvider.ClaudeAccount => """
            command -v claude >/dev/null || exit 1
            status=$(claude auth status --json 2>/dev/null) || exit 1
            printf '%s' "$status" | node -e 'try { process.exit(JSON.parse(require("node:fs").readFileSync(0, "utf8")).authMethod === "claude.ai" ? 0 : 1) } catch { process.exit(1) }'
            """,
        ModelProvider.CodexAccount =>
            $"command -v codex >/dev/null || exit 1\nstatus=$(codex {CodexOptions} login status 2>&1) || exit 1\n"
            + """printf '%s\n' "$status" | grep -Fxq 'Logged in using ChatGPT'""",
        _ => throw new ArgumentOutOfRangeException(nameof(provider)),
    });

    public static string LoginCommand(ModelProvider provider) => Profile(provider) + "\n" + (provider switch
    {
        ModelProvider.ClaudeAccount => """
            unset DISPLAY WAYLAND_DISPLAY
            export BROWSER=/bin/false
            timeout --foreground 8m claude auth login --claudeai
            """,
        ModelProvider.CodexAccount => $"timeout --foreground 8m codex {CodexOptions} login --device-auth",
        _ => throw new ArgumentOutOfRangeException(nameof(provider)),
    }) + """

        status=$?
        if [ "$status" -ne 0 ]; then
            printf '\nSign-in did not finish. Press Enter to close this window.\n'
            read -r _
        fi
        exit "$status"
        """;
}
