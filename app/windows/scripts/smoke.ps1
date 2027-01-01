param(
    [Parameter(Mandatory = $true)][string]$Executable,
    [Parameter(Mandatory = $true)][string]$EvidenceDirectory,
    [switch]$CheckChatLayout,
    [switch]$CheckActivityStatus,
    [switch]$CheckClipboard,
    [string]$SandboxFilesFixture,
    [ValidateSet("Claude", "Codex")][string]$WeeklyUsageHarness,
    [switch]$CheckGroupChats,
    [string]$GroupLocalModel,
    [ValidateSet('DeepSeek', 'Codex')][string]$GroupHarness = 'DeepSeek',
    [switch]$GroupFollowUp,
    [string]$SteeringModel,
    [ValidateSet('Codex', 'DeepSeek')][string]$SteeringHarness = 'Codex',
    [switch]$CheckGitHubContext,
    [switch]$CheckGroupAttachments
)

# Run with Windows PowerShell -STA on a fresh Windows CI desktop. No API key or tasks.
$ErrorActionPreference = 'Stop'
$tokens = $null
$privateVmParseErrors = $null
$null = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $PSScriptRoot 'setup-private-vm.ps1'), [ref]$tokens, [ref]$privateVmParseErrors)
if ($privateVmParseErrors.Count -gt 0) {
    $privateVmParseErrors | Format-List | Out-Host
    throw 'Private VM provisioning script has parse errors.'
}
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
New-Item -ItemType Directory -Force -Path $EvidenceDirectory | Out-Null
$checks = New-Object System.Collections.Generic.List[string]
$process = $null
$root = $null

function Find-Element([string]$id, [switch]$Visible) {
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    $condition = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::AutomationIdProperty, $id)
    while ([DateTime]::UtcNow -lt $deadline) {
        $element = $script:root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
        if ($null -ne $element -and (-not $Visible -or -not $element.Current.IsOffscreen)) { return $element }
        Start-Sleep -Milliseconds 200
    }
    throw "UI Automation element not found (Visible=$Visible): $id"
}
function Assert-State([bool]$condition, [string]$message) {
    if (-not $condition) { throw "FAIL: $message" }
    $script:checks.Add($message)
    Write-Host "PASS: $message"
}
function Find-NamedOption([string]$name) {
    $condition = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, $name)
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        $option = $script:root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
        if ($null -ne $option) { return $option }
        Start-Sleep -Milliseconds 100
    }
    return $null
}
function Select-ChatRow($element) {
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    while ($null -ne $element) {
        $pattern = $null
        if ($element.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pattern)) {
            $pattern.Select()
            return
        }
        $element = $walker.GetParent($element)
    }
    throw 'Chat row has no selection pattern.'
}
function Check-ProviderPicker([string]$target, $harness, $provider) {
    Assert-State (Reveal-Control $harness) "$target has a reachable harness selector"
    Assert-State (Reveal-Control $provider) "$target has a reachable provider selector"
    $harnessPicker = $harness.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern)
    $providerPicker = $provider.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern)
    $harnessPicker.Expand()
    Assert-State ($null -eq (Find-NamedOption 'Agent S (built-in)')) "$target omits the legacy built-in harness"
    $harnessPicker.Collapse()
    foreach ($harnessName in 'Claude Code', 'Codex', 'DeepSeek') {
        $harnessPicker.Expand()
        $harnessOption = Find-NamedOption $harnessName
        Assert-State ($null -ne $harnessOption) "$target offers $harnessName"
        $harnessOption.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()
        $harnessPicker.Collapse()
        $providerPicker.Expand()
        Assert-State ($null -ne (Find-NamedOption 'Ollama (on this PC)')) "$target with $harnessName offers Ollama"
        Assert-State ($null -ne (Find-NamedOption 'OpenRouter')) "$target with $harnessName offers OpenRouter"
        $matchingAccount = $null
        foreach ($account in 'Claude Code', 'Codex') {
            $condition = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::NameProperty, "Use $account account")
            $option = $script:root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
            if ($harnessName -eq $account) {
                Assert-State ($null -ne $option) "$target with $harnessName offers its account"
                $matchingAccount = $option
            }
            else { Assert-State ($null -eq $option) "$target with $harnessName hides the $account account" }
        }
        if ($null -ne $matchingAccount) { $matchingAccount.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select() }
        $providerPicker.Collapse()
        $selection = $harness.GetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern)
        $selectedHarness = $selection.Current.GetSelection() | Select-Object -First 1
        Assert-State ($null -ne $selectedHarness -and $selectedHarness.Current.Name -eq $harnessName) "$target provider selection preserves $harnessName"
    }
}
function Reveal-Control($element) {
    if (!$element.Current.IsOffscreen) { return $true }

    $scrollItem = $null
    if ($element.TryGetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern, [ref]$scrollItem)) {
        $scrollItem.ScrollIntoView()
        Start-Sleep -Milliseconds 200
        if (!$element.Current.IsOffscreen) { return $true }
    }

    # WinUI controls in a ContentDialog can lack ScrollItemPattern, and focus alone
    # need not move the viewport. Use the enclosing viewer's vertical scroll pattern.
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    for ($parent = $walker.GetParent($element); $null -ne $parent; $parent = $walker.GetParent($parent)) {
        $viewer = $null
        if (!$parent.TryGetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern, [ref]$viewer) -or
            !$viewer.Current.VerticallyScrollable) { continue }

        $noScroll = [System.Windows.Automation.ScrollPattern]::NoScroll
        $step = [Math]::Max(1, [Math]::Min(20, $viewer.Current.VerticalViewSize / 2))
        for ($percent = 0; ; $percent = [Math]::Min(100, $percent + $step)) {
            $viewer.SetScrollPercent($noScroll, $percent)
            Start-Sleep -Milliseconds 200
            if (!$element.Current.IsOffscreen) { return $true }
            if ($percent -eq 100) { break }
        }
    }

    $element.SetFocus()
    for ($attempt = 0; $attempt -lt 20 -and $element.Current.IsOffscreen; $attempt++) {
        Start-Sleep -Milliseconds 100
    }
    return -not $element.Current.IsOffscreen
}
function Capture([string]$name) {
    # Capture the real rendered window, not an HTML reproduction or mock image.
    Start-Sleep -Milliseconds 500
    $bounds = $script:root.Current.BoundingRectangle
    $area = [System.Drawing.Rectangle]::FromLTRB(
        [int][Math]::Max(0, $bounds.Left), [int][Math]::Max(0, $bounds.Top),
        [int][Math]::Min([System.Windows.Forms.SystemInformation]::VirtualScreen.Right, $bounds.Right),
        [int][Math]::Min([System.Windows.Forms.SystemInformation]::VirtualScreen.Bottom, $bounds.Bottom))
    if ($area.Width -le 0 -or $area.Height -le 0) { throw 'No visible desktop bounds for screenshot.' }
    $bitmap = New-Object System.Drawing.Bitmap($area.Width, $area.Height)
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    try {
        $graphics.CopyFromScreen($area.Location, [System.Drawing.Point]::Empty, $area.Size)
        $bitmap.Save((Join-Path $EvidenceDirectory "$name.png"), [System.Drawing.Imaging.ImageFormat]::Png)
    }
    finally { $graphics.Dispose(); $bitmap.Dispose() }
}
function Check-ComposerClipboard($composer) {
    $value = $composer.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
    $header = "Version:0.9`r`nStartHTML:{0:D10}`r`nEndHTML:{1:D10}`r`nStartFragment:{2:D10}`r`nEndFragment:{3:D10}`r`n"
    $prefix = '<html><body><!--StartFragment-->'
    $fragment = 'Review <a href="https://example.com/report">the report</a>.'
    $suffix = '<!--EndFragment--></body></html>'
    $start = ($header -f 0, 0, 0, 0).Length
    $end = $start + $prefix.Length + $fragment.Length + $suffix.Length
    $html = ($header -f $start, $end, ($start + $prefix.Length), ($end - $suffix.Length)) + $prefix + $fragment + $suffix

    $original = [System.Windows.Forms.Clipboard]::GetDataObject()
    try {
        $clipboard = New-Object System.Windows.Forms.DataObject
        $clipboard.SetData([System.Windows.Forms.DataFormats]::Html, $html)
        $clipboard.SetText('Review the report.')
        [System.Windows.Forms.Clipboard]::SetDataObject($clipboard)
        $composer.SetFocus()
        Assert-State $composer.Current.HasKeyboardFocus 'The dev composer has keyboard focus before pasting'
        [System.Windows.Forms.SendKeys]::SendWait('^v')
        $expected = 'Review [the report](<https://example.com/report>).'
        for ($attempt = 0; $attempt -lt 30 -and $value.Current.Value -ne $expected; $attempt++) {
            Start-Sleep -Milliseconds 100
        }
        Assert-State ($value.Current.Value -eq $expected) 'Pasting a hyperlink preserves its label and destination'
        $value.SetValue('')
    }
    finally {
        if ($null -eq $original) { [System.Windows.Forms.Clipboard]::Clear() }
        else { [System.Windows.Forms.Clipboard]::SetDataObject($original, $true) }
    }
}
function Complete-Smoke {
    $null = $process.CloseMainWindow()
    if (-not $process.WaitForExit(10000)) { throw 'Agent S did not close cleanly.' }
    if ($process.ExitCode -ne 0) {
        throw ('Agent S exited with code 0x{0:X8}.' -f $process.ExitCode)
    }
    Assert-State $true 'Native window exits cleanly'
    $report = @{ result = 'passed'; checks = @($checks); revision = $env:GITHUB_SHA; os = [Environment]::OSVersion.VersionString }
    $report | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $EvidenceDirectory 'smoke.json')
}
try {
    $env:AGENT_S_STARTUP_DIAGNOSTICS = Join-Path $EvidenceDirectory 'startup-error.txt'
    # Start past first-launch setup with its own data folder and no keys.
    $env:AGENT_S_DATA_DIR = Join-Path $EvidenceDirectory 'data'
    New-Item -ItemType Directory -Force -Path $env:AGENT_S_DATA_DIR | Out-Null
    Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'settings.json') -Value '{"FinishedFirstAgentSetup":true}' -Encoding ascii
    if ($CheckActivityStatus) {
        $entries = @(
            @{Role='Activity'; Tool='check'; Text='Read a draft'; Done=$true},
            @{Role='Activity'; Tool='check'; Text='Read a missing file'; Done=$true; Failed=$true},
            @{Role='Activity'; Tool='check'; Text='Check the draft'; Done=$true},
            @{Role='Agent'; Text='Finished checking the draft.'},
            @{Role='Activity'; Tool='check'; Text='Try the first sample'; Done=$true; Failed=$true},
            @{Role='Activity'; Tool='check'; Text='Try the second sample'; Done=$true; Failed=$true}
        )
        $fixture = @(@{Name='Activity smoke'; Target='ThisPc'; Entries=$entries})
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value (ConvertTo-Json -InputObject $fixture -Depth 4 -Compress) -Encoding ascii
    }
    if ($CheckChatLayout) {
        $prompt = 'Chat layout smoke prompt'
        $conversation = '[{"Name":"Layout smoke","Target":"ThisPc","Provider":"OpenRouter","ModelId":"organization/model-with-a-long-name-for-testing-the-narrow-chat-header","Entries":[{"Role":"You","Text":"Chat layout smoke prompt"},{"Role":"Sai","Text":"This reply should wrap within the chat column when the computer view is open.\n\n---\n\nThe divider should fit both layouts."}]}]'
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value $conversation -Encoding ascii
    }
    if ($SandboxFilesFixture) {
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value '[{"Name":"Files smoke","Target":"Private","Harness":"DeepSeek","Provider":"Ollama","ModelId":"gemma4","Entries":[]}]' -Encoding ascii
    }
    if ($WeeklyUsageHarness) {
        $seedHarness = if ($WeeklyUsageHarness -eq "Claude") { "ClaudeCode" } else { "Codex" }
        $seed = @(@{Name="Weekly usage smoke"; Target="ThisPc"; Harness=$seedHarness; Provider="${WeeklyUsageHarness}Account"; Entries=@()})
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR "conversations.json") -Value (ConvertTo-Json -InputObject $seed -Depth 4 -Compress) -Encoding ascii
    }
    if ($CheckGroupChats) {
        $beta = if ($GroupLocalModel) { @{Name="Beta"; Target="ThisPc"; Harness=$GroupHarness; Provider="Ollama"; ModelId=$GroupLocalModel} }
                else { @{Name="Beta"; Target="Sai"; ComputerId="missing-test-computer-b"} }
        $beta.Id = 'c807efe47e564ab39aa82bf7237b2522'
        $agents = @(@{Id="d887fe308b8347c9a05911dbf9cec99b"; Name="Idle fixture"; Target="ThisPc"; Provider="Ollama"},
                    @{Id="50b3f661573e4d9487c2a27709c0e48f"; Name="Alpha"; Target="Sai"; ComputerId="missing-test-computer-a"}, $beta)
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value (ConvertTo-Json -InputObject $agents -Depth 4 -Compress) -Encoding ascii
    }
    if ($CheckGitHubContext) {
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value '[{"Name":"Context smoke","Target":"ThisPc","Provider":"Ollama","Entries":[]}]' -Encoding ascii
    }
    if ($SteeringModel) {
        $seed = @(@{Name="Steering smoke"; Target="ThisPc"; Harness=$SteeringHarness; Provider="Ollama"; ModelId=$SteeringModel; Entries=@()})
        Set-Content -Path (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') -Value (ConvertTo-Json -InputObject $seed -Depth 4 -Compress) -Encoding ascii
    }
    $startedAt = Get-Date
    $process = Start-Process -FilePath $Executable -WorkingDirectory (Split-Path $Executable) -PassThru
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    while ([DateTime]::UtcNow -lt $deadline) {
        $process.Refresh()
        if ($process.HasExited) { throw "Agent S exited during startup (code $($process.ExitCode))." }
        if ($process.MainWindowHandle -ne [IntPtr]::Zero) {
            $root = [System.Windows.Automation.AutomationElement]::FromHandle($process.MainWindowHandle)
            break
        }
        Start-Sleep -Milliseconds 250
    }
    if ($null -eq $root) { throw 'Agent S did not expose a window within 45 seconds.' }
    $accounts = Find-Element 'AccountsButton'
    Assert-State $accounts.Current.IsEnabled 'Native window starts and Accounts is available'
    Assert-State (-not $accounts.Current.IsOffscreen) 'Accounts is visible inside the desktop work area'
    Assert-State (-not (Find-Element 'SendButton').Current.IsEnabled) 'Send stays disabled without credentials'
    # Like the macOS composer, Stop replaces Send only while a turn runs; when idle it is hidden.
    $stopCondition = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'StopButton')
    $stop = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $stopCondition)
    Assert-State ($null -eq $stop -or -not $stop.Current.IsEnabled) 'Stop stays disabled without a running turn'
    $newAgent = Find-Element 'NewAgentButton'
    Assert-State $newAgent.Current.IsEnabled 'New agent is available without a Sai account'
    if ($CheckActivityStatus) {
        $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
        foreach ($failureLabel in '1 failed', '2 failed') {
            $label = Find-NamedOption $failureLabel
            Assert-State ($null -ne $label -and !$label.Current.IsOffscreen) "The activity row shows $failureLabel"
            $header = $walker.GetParent($label)
            while ($null -ne $header -and $header.Current.ControlType -ne [System.Windows.Automation.ControlType]::Button) {
                $header = $walker.GetParent($header)
            }
            Assert-State ($null -ne $header) 'The failure count is inside a collapsible activity header'
            $rect = $header.Current.BoundingRectangle
            $bitmap = New-Object System.Drawing.Bitmap([int]$rect.Width, [int]$rect.Height)
            $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
            try {
                $graphics.CopyFromScreen([int]$rect.X, [int]$rect.Y, 0, 0, $bitmap.Size)
                $bitmap.Save((Join-Path $EvidenceDirectory "$failureLabel.png"))
                $green = $false
                $red = $false
                for ($x = 0; $x -lt $bitmap.Width; $x++) {
                    for ($y = 0; $y -lt $bitmap.Height; $y++) {
                        $color = $bitmap.GetPixel($x, $y)
                        if ($color.G -ge ($color.R + 60) -and $color.G -ge ($color.B + 30)) { $green = $true }
                        if ($color.R -ge ($color.G + 60) -and $color.R -ge ($color.B + 45)) { $red = $true }
                    }
                }
                if ($failureLabel -eq '1 failed') {
                    Assert-State ($green -and !$red) 'Mixed completed steps show a green check and a neutral failure count'
                }
                else {
                    Assert-State ($red -and !$green) 'An entirely failed activity still shows an error status'
                }
            }
            finally {
                $graphics.Dispose()
                $bitmap.Dispose()
            }
        }
        Complete-Smoke
        return
    }
    if ($CheckGitHubContext) {
        (Find-Element 'PanelToggle' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        (Find-Element 'MemoryTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        $github = Find-NamedOption 'GitHub context'
        Assert-State ($null -ne $github) 'The Memory panel offers GitHub context'
        $github.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Assert-State ($null -ne (Find-NamedOption 'Create a fine-grained token')) 'GitHub context offers fine-grained token setup'
        (Find-NamedOption 'Connect').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Assert-State ($null -ne (Find-NamedOption 'Enter a fine-grained GitHub token beginning with github_pat_.')) 'GitHub rejects invalid credentials before sending a request'
        (Find-NamedOption 'Done').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Complete-Smoke
        return
    }
    if ($SteeringModel) {
        $composerValue = (Find-Element 'Composer').GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        $composerValue.SetValue('Think of three names for a fictional garden. Reply with only your favorite name. Use no tools.')
        (Find-Element 'SendButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $steeringText = 'Reply with just ROSEMARY instead. Use no tools.'
        $composerValue.SetValue($steeringText)
        (Find-Element 'SendButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $steer = Find-Element 'SendSteering' -Visible
        Assert-State ($null -ne $steer) "$SteeringHarness offers to send the queued message to its active turn"
        $steer.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $deadline = [DateTime]::UtcNow.AddMinutes(3)
        do {
            Start-Sleep -Milliseconds 250
            $history = @(Get-Content -Raw (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') | ConvertFrom-Json)[0].Entries
            $delivered = @($history | Where-Object { $_.Role -eq 'You' -and $_.Text -eq $steeringText })
        } until ($delivered.Count -gt 0 -or [DateTime]::UtcNow -ge $deadline)
        Assert-State ($delivered.Count -eq 1) "The active $SteeringHarness turn acknowledges the instruction once"
        $stopDeadline = [DateTime]::UtcNow.AddMinutes(3)
        do {
            $stop = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $stopCondition)
            if ($null -eq $stop -or -not $stop.Current.IsEnabled) { break }
            Start-Sleep -Milliseconds 250
        } while ([DateTime]::UtcNow -lt $stopDeadline)
        Assert-State ($null -eq $stop -or -not $stop.Current.IsEnabled) 'The steered turn completes'
        $history = @(Get-Content -Raw (Join-Path $env:AGENT_S_DATA_DIR 'conversations.json') | ConvertFrom-Json)[0].Entries
        Assert-State (@($history | Where-Object { $_.Role -eq 'Agent' -and $_.Text -match 'ROSEMARY' }).Count -gt 0) 'The local model responds to the new instruction'
        Complete-Smoke
        return
    }
    if ($SandboxFilesFixture) {
        (Find-Element 'PanelToggle' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        (Find-Element 'FilesTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Assert-State ($null -ne (Find-Element 'SandboxFileLocation' -Visible)) 'Private computer opens its Files tab'
        $folder = Find-NamedOption "Open $SandboxFilesFixture"
        Assert-State ($null -ne $folder) 'The Dev sandbox fixture appears in the Files tab'
        $folder.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $file = Find-NamedOption 'Preview access-check.txt'
        Assert-State ($null -ne $file) 'Files opens a sandbox subfolder'
        $file.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Assert-State ($null -ne (Find-NamedOption 'sandbox parity test content')) 'A sandbox file opens in the native preview'
        (Find-NamedOption 'Close preview').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $up = Find-Element 'SandboxFilesUp' -Visible
        for ($attempt = 0; $attempt -lt 30 -and -not $up.Current.IsEnabled; $attempt++) { Start-Sleep -Milliseconds 100 }
        Assert-State $up.Current.IsEnabled 'Closing the preview restores the file controls'
        $up.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Assert-State ($null -ne (Find-NamedOption "Open $SandboxFilesFixture")) 'Up returns to the sandbox work folder'
        Complete-Smoke
        return
    }
    if ($WeeklyUsageHarness) {
        (Find-Element 'PanelToggle' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        (Find-Element 'MemoryTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        (Find-Element 'SidebarSession' -Visible).GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Expand()
        (Find-Element "${WeeklyUsageHarness}WeeklyUsage" -Visible).GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Expand()
        $weekly = Find-Element "${WeeklyUsageHarness}WeeklyUsageStatus" -Visible
        for ($attempt = 0; $attempt -lt 220 -and ($weekly.Current.Name -eq '' -or $weekly.Current.Name -like 'Checking*'); $attempt++) {
            Start-Sleep -Milliseconds 100
        }
        Assert-State ($weekly.Current.Name -notlike 'Checking*' -and $weekly.Current.Name -match 'Weekly usage is unavailable|% used|Couldn.t check|Could not|Codex|Claude Code') 'The account weekly usage section reaches a settled state'
        Complete-Smoke
        return
    }
    if ($CheckGroupChats) {
        $store = Join-Path $env:AGENT_S_DATA_DIR 'groups.json'
        $savedRoom = Test-Path $store
        if ($savedRoom) {
            Select-ChatRow (Find-Element 'GroupChatRow' -Visible)
        }
        else {
            (Find-Element 'GroupChatsButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
            (Find-Element 'GroupName' -Visible).GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue('Routing smoke room')
            foreach ($name in 'Alpha', 'Beta') {
                $nameCondition = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::NameProperty, $name)
                $checkBoxCondition = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::CheckBox)
                $condition = New-Object System.Windows.Automation.AndCondition($nameCondition, $checkBoxCondition)
                $member = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
                Assert-State ($null -ne $member) "Group creation offers $name"
                $member.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
            }
            (Find-NamedOption 'Create').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        }
        $groupRow = Find-Element 'GroupChatRow' -Visible
        Assert-State ($groupRow.Current.Name -eq 'Routing smoke room') 'Saved group appears as a sidebar row'
        $firstDm = Find-NamedOption "Idle fixture"
        Assert-State ($null -ne $firstDm -and $groupRow.Current.BoundingRectangle.Bottom -lt $firstDm.Current.BoundingRectangle.Top) "Group chats appear above individual chats in the sidebar"
        $groupComposer = Find-Element 'Composer' -Visible
        $groupSend = Find-Element 'SendButton' -Visible
        Assert-State (-not $groupSend.Current.IsEnabled) 'The group Send button stays disabled for an empty draft'
        if ($CheckClipboard) { Check-ComposerClipboard $groupComposer }
        $groupEditor = $groupComposer.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        $groupEditor.SetValue('Unsent group draft')
        Select-ChatRow (Find-NamedOption 'Idle fixture')
        $dmComposer = Find-Element 'Composer' -Visible
        $dmSend = Find-Element 'SendButton' -Visible
        Assert-State ((($groupComposer.GetRuntimeId() -join ',') -eq ($dmComposer.GetRuntimeId() -join ',')) -and
                      (($groupSend.GetRuntimeId() -join ',') -eq ($dmSend.GetRuntimeId() -join ','))) 'Group chats and DMs share the same composer and Send button'
        $dmEditor = $dmComposer.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        $dmEditor.SetValue('Unsent individual draft')
        Select-ChatRow (Find-Element 'GroupChatRow' -Visible)
        Assert-State ($groupEditor.Current.Value -eq 'Unsent group draft') 'Group opens inside the main window and keeps its own draft'
        Select-ChatRow (Find-NamedOption 'Idle fixture')
        $dmEditor = (Find-Element 'Composer' -Visible).GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        Assert-State ($dmEditor.Current.Value -eq 'Unsent individual draft') 'Switching back restores the individual chat draft'
        Select-ChatRow (Find-Element 'GroupChatRow' -Visible)
        if (!$savedRoom) {
            $groupEditor.SetValue('')
            $groupComposer.SetFocus()
            [System.Windows.Forms.SendKeys]::SendWait('@be')
            $null = Find-Element 'GroupMentionPicker' -Visible
            Assert-State ($null -ne (Find-NamedOption 'Beta (@beta)')) 'Typing a partial handle shows the matching group member'
            [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')
            $roomAfterCompletion = @(Get-Content -Raw $store | ConvertFrom-Json)[0]
            Assert-State ($groupEditor.Current.Value -eq '@beta ' -and $roomAfterCompletion.Requests.Count -eq 0) 'Enter completes the mention without sending a group message'
            $groupEditor.SetValue('')
        }
        $marker = if ($GroupFollowUp) { 'GROUP-FOLLOWUP' } else { 'GROUP-OK' }
        $code = if ($GroupFollowUp) { 'Reply with GROUP-FOLLOWUP. Use no tools.' }
                elseif ($GroupLocalModel) { '@beta Reply with GROUP-OK. Use no tools.' }
                else { '@beta route this synthetic request' }
        $previousSession = $null
        $previousRequestCount = 0
        if ($GroupFollowUp) {
            Assert-State ($savedRoom -and $GroupLocalModel) 'The follow-up test reopens a room with a local model'
            $before = @(Get-Content -Raw $store | ConvertFrom-Json)[0]
            $previousRequestCount = @($before.Requests).Count
            $previousSession = ($before.Members | Where-Object { $_.Session.Name -eq 'Beta' }).Session.HarnessSessions.$GroupHarness
            Assert-State (-not [string]::IsNullOrWhiteSpace($previousSession)) 'The first reply saved a group session'
            (Find-NamedOption 'Reply').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        }
        if (!$savedRoom -or $GroupFollowUp) {
            if ($CheckGroupAttachments) {
                Assert-State ($null -ne (Find-Element 'AttachButton' -Visible)) 'The group composer exposes the same attachment button'
                $attachment = Join-Path $EvidenceDirectory 'group-note.txt'
                Set-Content -LiteralPath $attachment -Value 'Group attachment smoke fixture' -Encoding ascii
                $original = [System.Windows.Forms.Clipboard]::GetDataObject()
                try {
                    $paths = New-Object System.Collections.Specialized.StringCollection
                    $null = $paths.Add($attachment)
                    [System.Windows.Forms.Clipboard]::SetFileDropList($paths)
                    $groupComposer.SetFocus()
                    [System.Windows.Forms.SendKeys]::SendWait('^v')
                    Assert-State ($null -ne (Find-NamedOption 'Remove group-note.txt')) 'Pasting a file adds a group attachment chip'
                }
                finally {
                    if ($null -eq $original) { [System.Windows.Forms.Clipboard]::Clear() }
                    else { [System.Windows.Forms.Clipboard]::SetDataObject($original, $true) }
                }
            }
            $groupEditor.SetValue($code)
            $groupComposer.SetFocus()
            Assert-State $groupComposer.Current.HasKeyboardFocus 'The group composer has keyboard focus before sending'
            [System.Windows.Forms.SendKeys]::SendWait('+{ENTER}')
            for ($attempt = 0; $attempt -lt 20 -and $groupEditor.Current.Value -notmatch "[`r`n]"; $attempt++) { Start-Sleep -Milliseconds 50 }
            Assert-State ($groupEditor.Current.Value -match "[`r`n]") 'Shift+Enter inserts a new line in the group composer'
            $groupEditor.SetValue($code)
            [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')
        }
        Assert-State ($null -ne (Find-NamedOption $code)) 'Group transcript shows the request'
        if ($GroupLocalModel) {
            $deadline = [DateTime]::UtcNow.AddMinutes(5)
        }
        else {
            Assert-State ($null -ne (Find-NamedOption ("Beta " + [char]0x00B7 + " Interrupted"))) 'Only the named member reaches the route availability check'
        }
        $saved = $null
        do {
            $saved = @(Get-Content -Raw $store | ConvertFrom-Json)[0]
            if (!$GroupLocalModel) { break }
            $requests = @($saved.Requests)
            if ($requests.Count -gt $previousRequestCount -and $requests[-1].Replies[0].State -eq 2) { break }
            Start-Sleep -Milliseconds 200
        } while ([DateTime]::UtcNow -lt $deadline)
        $request = @($saved.Requests)[-1]
        if ($CheckGroupAttachments) {
            Assert-State ($request.AttachmentNames.Count -eq 1 -and $request.AttachmentNames[0] -eq 'group-note.txt') 'The group transcript persists the attachment filename'
            Assert-State ($null -ne (Find-NamedOption 'group-note.txt')) 'The sent group message displays the attachment'
        }
        $betaId = ($saved.Members | Where-Object { $_.Session.Name -eq 'Beta' }).Session.Id
        Assert-State (@($request.Replies).Count -eq 1 -and $request.Replies[0].MemberId -eq $betaId) 'Saved room keeps the exact recipient'
        if ($GroupLocalModel) {
            Assert-State (@($saved.Requests).Count -gt $previousRequestCount -and $request.Replies[0].State -eq 2) 'The named group member completes the new local harness turn'
            $reply = @($request.Replies[0].Entries | Where-Object { $_.Role -eq 'Agent' -and $_.Text })
            Assert-State ($reply.Count -gt 0 -and ($GroupFollowUp -or ($reply.Text -match $marker))) 'The actual local reply is saved in the group transcript'
        }
        if ($GroupFollowUp) {
            $resumedSession = ($saved.Members | Where-Object { $_.Session.Name -eq 'Beta' }).Session.HarnessSessions.$GroupHarness
            Assert-State ($resumedSession -eq $previousSession -and $request.Quote -match 'GROUP-OK') 'A quoted follow-up keeps the room session and original reply'
        }
        (Find-Element 'GroupPanelToggle' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Assert-State ($null -ne (Find-NamedOption 'Group computers')) 'Group header opens the right computer sidebar'
        (Find-Element 'GroupActionsTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Assert-State ($null -ne (Find-NamedOption 'Action items (0)')) 'Group action items are scoped to the selected room'
        (Find-Element 'GroupContextTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Assert-State ($null -ne (Find-NamedOption 'GitHub context')) 'The group Context tab exposes GitHub'
        (Find-Element 'MemoryTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Assert-State ($null -ne (Find-NamedOption 'Assignment memory')) 'Group Memory shows assignment rules'
        (Find-Element 'GroupTasksButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $taskLabel = if ($GroupFollowUp) { 'Reply with GROUP-FOLLOWUP. (1/1)' } elseif ($GroupLocalModel) { '@beta Reply with GROUP-OK. (1/1)' } else { '@beta route this synthetic request (0/1)' }
        $task = Find-NamedOption $taskLabel
        Assert-State ($null -ne $task) 'Group Tasks lists the saved request and reply progress'
        $task.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        if (!$GroupFollowUp) {
            (Find-NamedOption 'Remember assignment').GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Expand()
            (Find-Element 'RememberGroupMember-beta' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
            (Find-Element 'MemoryTab' -Visible).GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
            Assert-State ($null -ne (Find-NamedOption 'Assign to Beta (@beta)')) 'A group task can save an assignment rule'
            (Find-Element 'GroupTasksButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        }
        if (!$GroupLocalModel -and !$savedRoom) {
            $similar = 'Please route this synthetic request again'
            $groupEditor.SetValue($similar)
            $groupComposer.SetFocus()
            for ($attempt = 0; $attempt -lt 20 -and !$groupSend.Current.IsEnabled; $attempt++) { Start-Sleep -Milliseconds 50 }
            Assert-State ($groupSend.Current.IsEnabled) 'An unaddressed follow-up can be sent'
            [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')
            Assert-State ($null -ne (Find-NamedOption $similar)) 'The unaddressed follow-up appears in the group transcript'
            $saved = @(Get-Content -Raw $store | ConvertFrom-Json)[0]
            $assigned = @($saved.Requests)[-1]
            Assert-State ($assigned.Text -eq $similar -and $assigned.Replies.Count -eq 1 -and
                $assigned.Replies[0].MemberId -eq $betaId) 'A similar unaddressed request goes to the remembered member'
        }
        Select-ChatRow (Find-NamedOption 'Idle fixture')
        Select-ChatRow (Find-Element 'GroupChatRow' -Visible)
        Assert-State ($null -ne (Find-NamedOption 'Group tasks')) 'Switching back restores the group sidebar tab'
        (Find-Element 'CloseSidebarButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        Complete-Smoke
        return
    }
    Capture 'startup'
    if ($CheckChatLayout) {
        $promptCondition = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::NameProperty, $prompt)
        $promptText = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $promptCondition)
        Assert-State ($null -ne $promptText -and -not $promptText.Current.IsOffscreen) 'Saved prompt is visible on startup'
        $computerCondition = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'MaximizeButton')
        $computer = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $computerCondition)
        Assert-State ($null -eq $computer -or $computer.Current.IsOffscreen) 'Computer view starts collapsed'
        if ($CheckClipboard) { Check-ComposerClipboard (Find-Element 'Composer' -Visible) }
        $hiddenPrompt = $promptText.Current.BoundingRectangle
        $hiddenSend = (Find-Element 'SendButton').Current.BoundingRectangle
        $hiddenAttach = (Find-Element 'AttachButton').Current.BoundingRectangle
        $hiddenComposer = (Find-Element 'Composer').Current.BoundingRectangle
        $model = Find-Element 'ModelPill'
        $approval = Find-Element 'ApprovalButton'
        $hiddenModel = $model.Current.BoundingRectangle
        Assert-State ($hiddenAttach.Right -lt $hiddenComposer.Left -and $hiddenComposer.Right -lt $hiddenSend.Left) 'The message field sits between Add files and Send'
        Assert-State ($hiddenModel.Left -lt $hiddenComposer.Left -and $hiddenModel.Right -lt $approval.Current.BoundingRectangle.Left) 'Model picker is on the left, clear of approval controls'
        Capture 'computer-view-hidden'
        $toggle = (Find-Element 'PanelToggle').GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
        $toggle.Invoke()
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            $openSend = (Find-Element 'SendButton').Current.BoundingRectangle
            $openPrompt = $promptText.Current.BoundingRectangle
            if ($openPrompt.Right -lt $hiddenPrompt.Right - 25 -and $openSend.Right -lt $hiddenSend.Right - 25) { break }
            Start-Sleep -Milliseconds 100
        }
        Assert-State ($openPrompt.Right -lt $hiddenPrompt.Right - 25) 'Prompt moves to the narrower chat right edge when the computer view opens'
        Assert-State ([Math]::Abs(($hiddenPrompt.Right - $hiddenSend.Right) - ($openPrompt.Right - $openSend.Right)) -le 3) 'Prompt and composer stay aligned across chat widths'
        $openModel = $model.Current.BoundingRectangle
        Assert-State ([Math]::Abs($openModel.Left - $hiddenModel.Left) -le 3 -and $openModel.Width -gt 0 -and
            $openModel.Right -lt $approval.Current.BoundingRectangle.Left) 'Long model picker stays on the left and clear of approval controls in the narrow chat'
        Capture 'computer-view-open'
        $computerTab = Find-Element 'ComputerTab'
        $tasksTab = Find-Element 'TasksTab'
        $memoryTab = Find-Element 'MemoryTab'
        $closeSidebar = Find-Element 'CloseSidebarButton'
        Assert-State ($computerTab.Current.BoundingRectangle.Right -le $tasksTab.Current.BoundingRectangle.Left -and
            $tasksTab.Current.BoundingRectangle.Right -le $memoryTab.Current.BoundingRectangle.Left -and
            $memoryTab.Current.BoundingRectangle.Right -le $closeSidebar.Current.BoundingRectangle.Left) 'Sidebar header orders Computer, Tasks, Memory and Close from left to right'
        $computerState = $computerTab.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern)
        Assert-State ($computerState.Current.ToggleState -eq 'On') 'Sidebar opens on Computer'
        $tasksTab.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Capture 'sidebar-tasks'
        Assert-State ($computerState.Current.ToggleState -eq 'Off') 'Selecting Tasks deselects Computer'
        $null = Find-Element 'SidebarActionItems' -Visible
        Assert-State $true 'Tasks shows action items'
        $memoryTab.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle()
        Capture 'sidebar-memory'
        Assert-State ($tasksTab.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Current.ToggleState -eq 'Off') 'Selecting Memory deselects Tasks'
        $null = Find-Element 'SidebarMemoryNotes' -Visible
        $null = Find-Element 'SidebarSession' -Visible
        Assert-State $true 'Memory shows notes and session information'
        $closeSidebar.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            $restoredPrompt = $promptText.Current.BoundingRectangle
            if ([Math]::Abs($restoredPrompt.Right - $hiddenPrompt.Right) -le 3) { break }
            Start-Sleep -Milliseconds 100
        }
        Assert-State ([Math]::Abs($restoredPrompt.Right - $hiddenPrompt.Right) -le 3) 'Prompt returns to its original position when the computer view closes'
        $window = $root.GetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern)
        (Find-Element 'FloatingChatButton' -Visible).GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        $activityId = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'ActivityOpenChat')
        $desktop = [System.Windows.Automation.AutomationElement]::RootElement
        $processId = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::ProcessIdProperty, $process.Id)
        $openActivity = $null
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            foreach ($candidate in $desktop.FindAll([System.Windows.Automation.TreeScope]::Children, $processId)) {
                if ($candidate.Current.NativeWindowHandle -eq $root.Current.NativeWindowHandle) { continue }
                $openActivity = $candidate.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $activityId)
                if ($null -ne $openActivity) { $activityWindow = $candidate; break }
            }
            if ($null -ne $openActivity -and $window.Current.WindowVisualState -eq 'Minimized') { break }
            Start-Sleep -Milliseconds 100
        }
        Assert-State ($null -ne $openActivity -and -not $openActivity.Current.IsOffscreen) 'This PC opens a floating activity window'
        Assert-State ($window.Current.WindowVisualState -eq 'Minimized') 'Floating chat reveals the desktop by minimizing the main window'
        if ($CheckClipboard) {
            $message = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::NameProperty, 'Message')
            $floatingComposer = $activityWindow.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $message)
            Assert-State ($null -ne $floatingComposer) 'The floating chat has its own composer'
            Check-ComposerClipboard $floatingComposer
        }
        $openActivity.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
        for ($attempt = 0; $attempt -lt 30 -and $window.Current.WindowVisualState -eq 'Minimized'; $attempt++) {
            Start-Sleep -Milliseconds 100
        }
        Assert-State ($window.Current.WindowVisualState -ne 'Minimized') 'Opening the full conversation restores the main window'
        Complete-Smoke
        return
    }
    $newAgent.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    # With a saved Sai key, the dialog can start on Cloud; choose Private explicitly.
    $privateTarget = Find-Element 'TargetPrivate'
    $privateTarget.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()
    # A fresh PC shows the one-button setup checklist; a ready PC shows the local model picker.
    $setupCondition = New-Object System.Windows.Automation.OrCondition(
        (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'PrivateSetup')),
        (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'PrivateModel')))
    $localSetup = $null
    for ($i = 0; $i -lt 75 -and $null -eq $localSetup; $i++) {
        $localSetup = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $setupCondition)
        if ($null -eq $localSetup) { Start-Sleep -Milliseconds 200 }
    }
    Assert-State ($null -ne $localSetup) 'Private dialog exposes the setup button or local model'
    if (!(Reveal-Control $localSetup)) {
        Capture 'private-agent-unreachable'
        throw "FAIL: $($localSetup.Current.AutomationId) stayed offscreen after scrolling the Private dialog."
    }
    Assert-State $true 'Private setup or local model is reachable in the dialog'
    Capture 'private-agent'
    $privateHarness = Find-Element 'PrivateHarness'
    if ($privateHarness.Current.IsEnabled) {
        Check-ProviderPicker 'Private' $privateHarness (Find-Element 'PrivateProvider')
    }
    $thisPcTarget = Find-Element 'TargetThisPc'
    $thisPcTarget.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()
    Check-ProviderPicker 'This PC' (Find-Element 'PcHarness') (Find-Element 'PcProvider')
    $boxTarget = Find-Element 'TargetBox'
    $boxTarget.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()
    Assert-State (Reveal-Control (Find-Element 'BoxName')) 'Simular Box is selectable and its box name field is reachable'
    $cancelCondition = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, 'Cancel')
    $cancel = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cancelCondition)
    if ($null -eq $cancel) { throw 'New agent dialog has no Cancel control.' }
    $cancel.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    Start-Sleep -Milliseconds 300
    $invoke = $accounts.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
    $invoke.Invoke()
    # Keys live in Windows Credential Locker: a clean runner shows masked key fields; a PC with saved keys shows "Saved".
    function Find-KeyState([string]$id) {
        $either = New-Object System.Windows.Automation.OrCondition(
            (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::AutomationIdProperty, $id)),
            (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::AutomationIdProperty, "${id}Saved")))
        for ($i = 0; $i -lt 75; $i++) {
            $found = $script:root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $either)
            if ($null -ne $found) { return $found }
            Start-Sleep -Milliseconds 200
        }
        throw "UI Automation element not found: $id"
    }
    $key = Find-KeyState 'SaiApiKey'
    Assert-State ($key.Current.AutomationId -eq 'SaiApiKeySaved' -or $key.Current.IsPassword) 'Settings shows a masked Sai API-key field (or the saved key)'
    $boxKey = Find-KeyState 'BoxApiKey'
    Assert-State (($boxKey.Current.AutomationId -eq 'BoxApiKeySaved' -or $boxKey.Current.IsPassword) -and (Reveal-Control $boxKey)) 'Settings shows a reachable masked Simular Box key field (or the saved key)'
    Capture 'accounts'
    $cancelCondition = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, 'Done')
    $cancel = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cancelCondition)
    if ($null -eq $cancel) { throw 'Settings dialog has no Done control.' }
    $cancel.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    Start-Sleep -Milliseconds 300
    Assert-State (Find-Element 'AccountsButton').Current.IsEnabled 'Settings closes back to the native window'
Complete-Smoke
}
catch {
    Get-WinEvent -FilterHashtable @{ LogName = 'Application'; StartTime = $startedAt } -ErrorAction SilentlyContinue |
        Where-Object { $_.ProviderName -in @('Application Error', '.NET Runtime', 'Windows Error Reporting') } |
        Select-Object TimeCreated, ProviderName, Id, Message | Format-List | Out-String |
        Set-Content (Join-Path $EvidenceDirectory 'windows-events.txt')
    if (Test-Path (Join-Path $EvidenceDirectory 'startup-error.txt')) {
        Get-Content (Join-Path $EvidenceDirectory 'startup-error.txt') | Write-Host
    }
    @{ result = 'failed'; error = $_.Exception.Message; checks = @($checks) } |
        ConvertTo-Json -Depth 4 | Set-Content (Join-Path $EvidenceDirectory 'smoke.json')
    throw
}
finally {
    if ($null -ne $process -and -not $process.HasExited) { Stop-Process -Id $process.Id -Force }
}
