# Agent S for Mac

Agent S is a native macOS app for computer-use agents. Choose a Linux VM on your Mac,
let an agent work in your Mac apps with approvals, or connect to a Sai computer or
Simular Box. Each agent has its own conversation and can pick up where it left off.


![Agent S showing a demo conversation, the Sai computer, and session context](screenshots/agent-s-cloud.png)

*Demo conversation with the cloud computer and session context beside the chat. The computer panel shows an illustrative desktop.*

<details>
<summary>See an approval on This Mac</summary>

![Agent S asking for approval to open Notes on this Mac](screenshots/agent-s-mac-approvals.png)

</details>

## Build and run

Agent S requires an Apple Silicon Mac with macOS 14 or later. To build from source, install
Xcode 27 or later with Swift 6.4 or later and Go 1.26 or later. Build and open Agent S Dev from the repository root.

```sh
cd app/macos
./scripts/bundle.sh
open "build/Agent S Dev.app"
```

Agent S Dev has a black icon and uses its own settings, Keychain entries, and sandbox in
`~/Library/Application Support/Agent S Dev`. You can run it alongside the released Agent S
in Applications.

The build script signs Agent S Dev for local development by default. It also bundles the
DeepSeek Harness runtime: on the first build, `scripts/vendor-deepseek.sh` downloads the pinned
Node.js release and installs the packages in `DeepSeekRuntime/package-lock.json`, so that build
needs network access. Run `./scripts/test.sh` from `app/macos/` to run the Swift test suite, and
`./scripts/vendor-deepseek.sh --check` to test the bundled runtime with synthetic model and tool
servers. After updating DeepSeek Harness in `DeepSeekRuntime/package.json`, regenerate the lock
file and run `./scripts/vendor-deepseek.sh --trace` to update the list of packages Agent S ships.

Closing the last window keeps the app, active turns, and the VM running. Click the app in
the Dock to reopen the window, or choose **Quit** from its app menu.

The distributed app checks for updates automatically. Choose **Agent S → Check for Updates…** to
check manually. To upgrade from v0.3.3, quit Agent S and use the new DMG to replace the app
in Applications. Your agents and conversations stay in Application Support.

### Sandbox networking

**Settings → Sandbox Network** defaults to **Follow this Mac’s network**. The sandbox’s IPv4
connections use sockets on this Mac, and its DNS uses the macOS resolver. Connected VPNs apply
their policies to those Mac connections. Use fully qualified names for resources that rely on
VPN DNS search domains. Choose **Standard sandbox network** to use Apple’s VM NAT. Restart the
sandbox to apply a change.

Saved sandbox state uses the network mode it was created with. Choose that mode to resume it,
or use **Discard saved state and start…** to boot in the selected mode. Files saved to the
sandbox disk carry over.

Open the **Action Items** tab to see computer approvals and open work alongside
Slack and Gmail requests. A group chat includes open work from its members'
configured computers. Filter by source, or check work for one agent to run it in
one turn or delete it from that agent's memory.

## Edit memory

Open **Memory** in a group chat to edit the Markdown document shared with all
members. Changes save automatically. Members can revise it after successful
replies. **History** lets you preview and restore previous versions. Assignment
rules remain separate below the editor.

For an individual agent, the document follows the selected computer and model.
**Private** text stays out of prompts. Use Markdown checkboxes such as
`- [ ] Review the release` to include work in Action Items. Documents have an
8,192-byte limit. Older notes larger than this remain editable and automatic
updates resume once the text fits.

## Choose how an agent runs

On first launch, pick a harness and model for **Linux Sandbox**, then click
**Set up agent** to download and start the sandbox. **Nemotron 3 Nano 4B** is
the default Ollama model. The model browser shows input support and estimated
download sizes for local models. Onboarding warns if the selected model is
likely to need more memory than your Mac can spare. The setup screen can open
the Ollama installer and download your selected model. Open chat when the
sandbox and model are ready, or use **Set up a cloud agent…** to add one.
The new chat offers sample tasks. Click one to fill the composer, where you can
edit it before sending.

Click **+** in the sidebar, name the agent, and select **Runs**. For **Private Cloud Computer**, choose a
computer first. Choose the harness and **Provider** when prompted. To change an existing
agent's configuration, right-click it and choose **Agent Settings…**. Each **Linux Sandbox**
agent keeps the provider selected when it was created. To use a different provider,
create a new agent.

| Runs on | Harness | Model provider |
| --- | --- | --- |
| **Linux Sandbox** | Claude Code | Ollama, OpenRouter, Claude Code account |
| **Linux Sandbox** | Codex | Ollama, OpenRouter, Codex account |
| **Linux Sandbox** | DeepSeek | Ollama, OpenRouter |
| **This Mac** · your Mac apps and files | Claude Code | Ollama, OpenRouter, Claude Code account |
| **This Mac** · your Mac apps and files | Codex | Codex account |
| **This Mac** · your Mac apps and files | DeepSeek | Ollama, OpenRouter |
| **Private Cloud Computer** · Sai computer | Sai | Sai API, with models available on your Sai account |
| **Private Cloud Computer** · Simular Box | Claude Code | Ollama, OpenRouter, Claude Code account |
| **Private Cloud Computer** · Simular Box | Codex | Ollama, OpenRouter, Codex account |
| **Private Cloud Computer** · Simular Box | DeepSeek | Ollama, OpenRouter |

The display button beside the chat opens the computer panel, where you can watch the
Linux VM or cloud computer and see the agent's session context.

### Local macOS VM

On an Apple silicon Mac running macOS 27 or later, select **macOS Sandbox**
from **Runs** in first-run setup or when creating a new agent.
Agent S downloads macOS directly from Apple, installs it on a 50 GB sparse disk,
and opens the desktop with a local guest account. Setup continues in the background
if you leave the screen. Return to the macOS choice to start the VM or show its window.

To run agents inside the guest, install Agent S there and choose **Runs → This Mac**
when creating an agent. Use the guest’s Apple menu to shut it down when you’re done.

### Linux Sandbox

1. If the sandbox hasn’t been set up, click **Set up** in the chat or
   **Settings → Computer → Set up the computer**. Setup downloads a Debian 13 ARM64
   image and creates a sparse 32 GB disk that grows with use.
2. When creating the agent, set **Runs** to **Linux Sandbox** and select a **Provider**.
   For **Ollama**, start [Ollama](https://ollama.com/) 0.14 or later on your Mac and
   select or download a local model in **Agent Settings… → Model**. The default is
   `gemma4`. For **OpenRouter**, add your API key and choose a hosted model.
3. Turn on the VM from the chat or computer panel. The first boot needs internet access
   to install the desktop and tools in the VM. Wait for setup to finish, then send a message.
   One agent can use the shared Linux desktop at a time.

Choose **2 GB**, **4 GB**, or **6 GB** during onboarding or in **Settings → Computer → Memory**.
The default is **2 GB**. Changes apply when you start a powered-off sandbox. Ollama uses
memory on the Mac separately, so budget host memory for the model too. In the computer panel, use **Take over**
to send mouse and keyboard input to the VM.

On Apple silicon, quitting Agent S saves the running sandbox when the Mac and VM
configuration support it. Reopen Agent S to resume open apps and windows. **Turn off**
shuts down the sandbox, and settings such as a new memory allocation apply on the next
full start. The sandbox disk keeps files and sign-ins across either action.

Chromium stays open between tasks while the sandbox is running. To use a subscription,
select **Use Claude Code account** or **Use Codex account** as the provider. Start the
sandbox and choose **Sign in** above the composer.

- **Codex** shows a one-time code in Agent S and opens your Mac browser. Enter the code
  there. Agent S detects when sign-in completes, and Codex stores its credentials in
  the sandbox. An older Codex version may show the code in the Computer panel.
  [Enable device-code sign-in for Codex](https://learn.chatgpt.com/docs/auth#login-on-headless-devices)
- **Claude Code** opens its sign-in page in your Mac’s browser. Finish signing in
  there and return to Agent S. Claude Code stores its credentials in the sandbox.

### This Mac

1. Install the CLI you chose for the agent. [Claude Code setup](https://code.claude.com/docs/en/setup) · [Codex CLI setup](https://learn.chatgpt.com/docs/cli). Agent S includes [DeepSeek Harness](#deepseek-harness).
2. Agent S includes Node.js and Simulang for Mac automation. No global npm installation is required.
3. In **Settings → Mac Permissions**, allow **Accessibility**. Enable **Screen Recording**
   if you want the agent to take screenshots. These permissions apply to Agent S and are
   shared across its agents. Screen Recording may require reopening the app.
4. For on-device inference, start Ollama on your Mac. Set **Runs** to **This Mac**,
   select **Claude Code** or **DeepSeek** with **Ollama**, and choose a local model.
5. Send a message and review proposed actions in the chat or in the floating **Agent Activity**
   panel while another app is in front. Review observation commands here too.
   **Approve for this task** approves the remaining actions in the current turn.
   You can stop a turn from either window.

#### If `mac tree` reports a missing `KeyboardController` export

Simulang CLI 6.0.0 can install `@simular-ai/simulang-js` 19.0.0, which lacks the
keyboard and mouse controllers used by `mac-ui.mts`. Check which library the script
loads. For development builds, replace `.agent-s` with `.agent-s-dev` in both steps.

```sh
simulang which "$HOME/.agent-s/bin/mac-ui.mts"
```

If it reports `19.0.0` with `source: bundled`, install a compatible version next to
the script as a temporary workaround. This leaves the global CLI unchanged.

```sh
npm install --prefix "$HOME/.agent-s/bin" --no-save --ignore-scripts @simular-ai/simulang-js@10.1.0
simulang which "$HOME/.agent-s/bin/mac-ui.mts"
```

Look for `10.1.0` and `source: script-local`, then retry the action in Agent S.
Unlike library version 6.0.0, 10.1.0 also provides `AccessibilityTree.fromWindow`
for `mac gui_plan`. Agent S rewrites `mac-ui.mts` on each turn, so edits to that
file won't persist.

### Sai computer

Create a **Private Cloud Computer → Sai computer** agent. Add your Sai API key in **Settings → Accounts**
or in the new-agent form, then choose a computer and model from your Sai account.
Sending a message can wake a sleeping Sai cloud computer. You can also use **Wake computer**
in the computer panel when Sai makes that action available. For a computer you enrolled,
make sure its Sai runtime is online.
[Sai API keys](https://platform.simular.ai/api-keys) · [Sai computer lifecycle](https://platform.simular.ai/documentation/concepts/computers)

### Simular Box

Create a **Private Cloud Computer → Simular Box** agent. Add your personal Box key in **Settings → Accounts**
and leave the **Box** field empty for your default Box, or enter the name of a specific Box.
The selected CLI runs on your Mac and uses the Box's tools.
[Box access keys](https://box.simular.ai/access)

Install Claude Code or Codex using the links above. DeepSeek Harness is included.

### DeepSeek Harness

For **This Mac** and **Simular Box**, Agent S runs the DeepSeek Harness release it was built with
(0.2.2-rc.5) on its own signed copy of Node.js. Each agent keeps one harness process for its
conversation, so follow-up messages start without relaunching it. **Stop** ends the process, and
the next message continues the same conversation. A harness with no messages for 15 minutes
exits until the next message. Development builds without the bundled runtime use
`AGENT_S_DSH_RUNTIME` (a folder built by `scripts/vendor-deepseek.sh`) or an installed `dsh` of
the same version.

### Model setup

- **Ollama** runs on the Mac and is needed when you select it as the provider. You can
  check the connection in **Settings → Ollama** and download a model in **Agent Settings…**.
- **OpenRouter** requires an API key in **Settings → Accounts**. Search by model or provider
  in the OpenRouter model settings or enter a model ID. **Request Zero Data Retention (ZDR)**
  applies to all OpenRouter agents. [OpenRouter keys](https://openrouter.ai/keys)
- **Cerebras (ZDR)** is available with **DeepSeek Harness**. Enter a Cerebras API key in the
  agent's model settings and use the prefilled `gpt-oss-120b` model or enter another Cerebras model ID.
  The key is stored in the Mac Keychain. Cerebras's ZDR policy covers inference inputs and outputs.
  Processed prompt prefixes are automatically cached in memory for up to one hour.
  [Privacy policy](https://www.cerebras.ai/privacy-policy) · [Prompt caching](https://inference-docs.cerebras.ai/capabilities/prompt-caching)
- **Claude Code account** and **Codex account** use automatic model selection. After
  creating the agent, choose **Sign in with Claude Code…** or **Sign in with ChatGPT…**.
  The installed CLI handles sign-in in an app-specific profile.

## MCP servers

Open **Settings → MCP Servers**, choose **Manage Servers** beside a Codex, Claude Code or
DeepSeek agent on This Mac, then choose **Add Server**. Enter a name and either an HTTPS
Streamable HTTP endpoint (HTTP is accepted on loopback) or an absolute path to a local
stdio executable and its arguments as a JSON array. Use the secure token field for a bearer
token or a local environment variable ending in `_KEY` or `_TOKEN`. Editing the endpoint
clears the token. Only connect trusted servers. Discovery launches local programs with your
Mac account’s privileges, even before you enable tools.

Choose **Discover Tools**, select the tools, enable access and save. Repeat for each agent
that needs access. Settings and credentials live in the login Keychain. Group replies use
the participating agent’s grants. Linux VM and cloud agents have no access to this bridge.
Start a new conversation if an existing Codex thread predates these tools.

Agents use `list_mcp_tools` to discover allowed schemas and `call_mcp_tool` to invoke one
tool with your approval. The model receives tool results. Each operation opens a fresh MCP
session, so tools that require state from an earlier session are unsupported. Disable the
server or remove it in the same settings panel to revoke access.

## Permissions and data

- Choose **Ollama** and a local model for on-device inference. This works with
  **Sandbox on This Mac** and with **This Mac** when the harness is **Claude Code** or **DeepSeek**.
- **Sandbox on This Mac** agents share the guest desktop and files. The guest can reach the internet,
  shares the clipboard, and can read and write the app's shared folder at
  `~/Library/Application Support/Agent S/share` (`/mnt/sai` in the VM).
  Sending a message starts the task in the VM by default. Choose **Ask for approval**
  in the chat header to confirm future sandbox runs before they start. Sandbox CLI
  sign-ins live in the guest and are accessible to other agents using that sandbox.
  Each agent has a background browser. For tasks that use an open tab or an existing
  account, agents can use the visible Chromium browser and its current sign-ins.
  You can ask an agent to use your open browser. It can also switch there when its
  background browser needs a login for an account you asked it to use.
- **This Mac** uses the Mac's apps, Terminal, and files with approvals for actions.
- Hosted providers receive prompts and tool results sent to the model, which can include
  web pages, file contents, and screenshots. Agent S stores the OpenRouter key in the
  Mac's Keychain and forwards guest model requests through the app's proxy.
- **Sai** receives tasks and runs them on the selected computer. **Simular Box**
  receives tool calls and their inputs even when the agent uses Ollama. A hosted
  model provider can also receive Box tool results used as model context. The app
  identifies itself when connecting to Sai and Simular Box.
- The app keeps its chat history and agent settings in
  `~/Library/Application Support/Agent S`. Sai, Box, and OpenRouter API keys are
  stored in the macOS Keychain.

## Source layout

- [Sources/AgentS](Sources/AgentS) contains the SwiftUI app, agent sessions, provider
  integrations, and Virtualization framework runtime.
- [Sources/AgentSCore](Sources/AgentSCore) contains mode and provider rules, guest
  setup, harness commands, and stream parsers.
- [Tests/AgentSCoreTests](Tests/AgentSCoreTests) contains the Swift tests.
- [DeepSeekRuntime](DeepSeekRuntime) pins the bundled DeepSeek Harness packages and holds the
  tools that select and prune them.

### Regression check for approvals

For Codex, DeepSeek, and Claude Code in **Sandbox on This Mac**, check that **Send**
starts a run directly with the default **Auto approve** setting, including in older
chats. Choose **Ask for approval**, send again, and check that the run waits for
confirmation. Confirm that **Auto approve** clears a pending run confirmation and
persists for future runs. In a group chat, the group's choice applies to new runs.
Check that **Ask for approval** on Simular Box still confirms the task start and
that on This Mac it asks before an action such as opening an app.

### Regression checks for group chat

- With two members whose handles overlap, such as `@reviewer` and `@reviewer-2`,
  end a message with `@reviewer` and press Enter. The message should send as
  typed and reach `@reviewer`. In the same group, type a sentence ending in a
  partial handle such as `@rev` and attach an image. Press Enter with the
  default suggestion highlighted. It should replace only the partial handle,
  add a space, and keep the cursor ready for more typing. The preceding text and
  attachment should stay in the draft, with no text selected. Repeat with a bare
  `@`, and use the arrow keys to confirm a different suggestion. Shift+Enter
  should insert a newline.
- Start a long reply from one agent and address a new message to an idle
  agent in the same group. Use agents on This Mac or separate computers so
  the second reply can start immediately. Send another request to the first
  agent and check that the busy choices still appear. Repeat with two agents
  sharing the same Sandbox, Sai computer, or Box and check that the second
  agent waits for that computer.
- Ask the group a question without naming a member, then make the member the
  group picked stop with an error it cannot recover from, such as turning off
  the computer it runs on. Check that the chat shows the stop, then says another
  member is taking over, and that the new member's reply accounts for what the
  first one left. Name a member with `@` and stop it the same way: it should keep
  its own stop and no one should take over.
- Open **Tasks** in a room saved by a build from before #441, where many rows
  read "Fix local VM clipboard". After relaunching, each of those rows should read
  the request it was created from, and a task that already had its own title
  should be unchanged. The same check applies to **Tasks** in an individual chat.
- Make a member stop on a timeout, then open **Manage members**. Each member should stay on one
  row, with the agent on the left and an orange **Cooling down · N min** pill on the right. The
  **Profile** popover should show the bar of runs that finished and name the stop. Ask a request two members fit equally: the
  one that did not stop should answer. Ask a request only the cooling member fits: it should
  still get the work. Stop the same member twice and the wait should grow; let it run out and
  the row should return to **Ready**. A member that has never run should read **Untested**
  and should not be held back.
- Close the right sidebar. The conversation header should offer one round **Computer**
  button, not one per panel. Open it: the panel's header should show **Computer**,
  **Tasks** and, in a group, **Memory** as tabs, with the close button last, all against
  the panel's right edge. Hovering the close button should tint it like a tab, and
  clicking it should collapse the panel. **Memory** should show the shared editor and
  expandable assignment rules. Check autosave and restore a previous version; a single agent's panel should have no
  **Memory** tab.

### Regression checks for Box sign-in

- With a fresh data folder, finish the first-agent setup. In the sidebar, choose
  **Claim**, then **Sign in to Simular Box**. Complete sign-in in the browser and
  confirm the sidebar shows the Box reported by the server. Open the row and
  verify it opens that Box. Check that the Dock approval count stays the same.
- Repeat with an installed Box harness and a configured model provider. Check that the
  first chat opens. With no compatible harness, check that the sidebar offers
  **Install Claude Code** and creates no agent.
- Cancel in the app and in the browser. Check that the app returns to the sign-in
  button. Dismiss the offer and verify **Settings → Accounts** still offers sign-in
  and the key fallback. Verify a Box agent with a custom endpoint still uses its
  saved endpoint key.

## Publishing

The bundle identifier is `ai.simular.agent-s`. The full macOS app is intended for
direct distribution as a Developer ID–signed, notarized DMG. A Mac App Store build
would need to meet Apple's sandbox requirements for its automation features.
[Apple's macOS distribution options](https://developer.apple.com/macos/distribution/)

### Set up the release Mac

Install the organization's **Developer ID Application** signing identity, store
notarization credentials, and generate the Sparkle update key once. Run these commands
from `app/macos`. The Sparkle tools are under the SwiftPM scratch directory if you use
`--scratch-path`. [Sparkle setup](https://sparkle-project.org/documentation/)

```sh
swift package resolve
sparkle_bin="$PWD/.build/artifacts/sparkle/Sparkle/bin"
xcrun notarytool store-credentials agent-s-notary
"$sparkle_bin/generate_keys" --account agent-s
```

Keep the Sparkle private key in the release Mac's Keychain and reuse its public key for
each release. The release script embeds that public key and configures
`https://agent-s.ai/appcast.xml` as the default update feed.

### Build and verify a release

Set `CFBundleShortVersionString` to the release version and increment `CFBundleVersion`
in `Resources/Info.plist`. Sparkle compares the build number to find newer releases.

```sh
sparkle_public_key=$("$sparkle_bin/generate_keys" --account agent-s -p)
SIGN_IDENTITY='Developer ID Application: Your Organization (TEAMID)' \
  NOTARY_KEYCHAIN_PROFILE=agent-s-notary \
  SPARKLE_PUBLIC_ED_KEY="$sparkle_public_key" ./scripts/release.sh
```

The script builds and signs the production `Agent S.app` and disk image, submits the DMG to Apple, and staples
the approved ticket. It writes the versioned DMG and SHA-256 checksum to `build/`.
[Apple's notarization workflow](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow)

Verify Gatekeeper on a clean Apple Silicon Mac. Test a fresh install and an upgrade from
v0.3.3, including macOS permissions, sandbox startup, and Sai and Box sign-in. The app
verifies the pinned Debian archive before unpacking. Publish a privacy policy that
covers the modes shipped in the release.

For an in-app update test, build two increasing versions against the same staging HTTPS feed
using `SPARKLE_FEED_URL`. Publish the newer test DMG and its signed feed to staging,
then use **Check for Updates…** in the older build. Confirm that the app installs the newer
build and reopens with its existing agents, chats, and sandbox.

Verify the account integrations for the intended distribution. OpenAI documents
**Sign in with ChatGPT** for commercial or hosted integrations in place of the current
Codex App Server authentication. Anthropic's terms govern the use of Claude Code in a product.
[Codex authentication](https://learn.chatgpt.com/docs/app-server#auth-endpoints) · [Claude Code terms](https://code.claude.com/docs/en/legal-and-compliance)

### Publish the DMG and update feed

Attach the verified DMG and checksum to a GitHub Release for the tested commit. Then
stage the final stapled DMG and generate the feed. Use the exact GitHub Release tag
in `tag`. To embed release notes, add an HTML or Markdown file with the DMG's base name
to the staging directory before running `generate_appcast`.

```sh
version=$(plutil -extract CFBundleShortVersionString raw -o - Resources/Info.plist)
tag="v$version"
staging=$(mktemp -d)
cp "build/Agent-S-macOS-${version}-arm64.dmg" "$staging/"
"$sparkle_bin/generate_appcast" --account agent-s --maximum-deltas 0 \
  --download-url-prefix "https://github.com/simular-ai/Agent-S/releases/download/$tag/" \
  --embed-release-notes -o "$staging/appcast.xml" "$staging"
```

Publish the generated `appcast.xml` verbatim as `website/appcast.xml`. The Pages workflow
deploys it when the change reaches `main`. Sparkle signs both the archive and the feed, so
regenerate the feed if its XML changes. Verify the deployed HTTPS feed and the release
download before announcing the update. [Sparkle publishing guide](https://sparkle-project.org/documentation/publishing/)

[Repository license](../../LICENSE)
