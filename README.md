<h1 align="center">
  <img src="images/agent_s.png" alt="Logo" style="vertical-align:middle" width="60"> Agent S:
  <small>Open Computer Use</small>
</h1>

<p align="center">
  <b>An open-source computer-use agent with a fully private on-device mode.</b><br>
  Choose Sandbox on This Mac and a local Ollama model to run the agent and model inference on your Mac.
</p>

<p align="center">
  <a href="https://github.com/simular-ai/Agent-S/releases/download/v0.3.12/Agent-S-macOS-0.3.12-arm64.dmg">
    <img src="https://img.shields.io/badge/Download%20Agent%20S-0969da?style=for-the-badge&amp;logo=apple&amp;logoColor=white" alt="Download Agent S for Mac">
  </a>
  &nbsp;
  <a href="https://github.com/simular-ai/Agent-S/releases/download/v0.3.12/AgentS-Windows-x64-Setup-v0.3.12.exe">
    <img src="https://img.shields.io/badge/Download%20Agent%20S-0969da?style=for-the-badge&amp;logo=windows&amp;logoColor=white" alt="Download Agent S for Windows">
  </a>
  <br>
  Apple Silicon · macOS 14 or later &nbsp;·&nbsp; Windows 10/11 x64 — installer <code>.exe</code>, or the <a href="https://github.com/simular-ai/Agent-S/releases/download/v0.3.12/AgentS-Windows-x64-Portable-v0.3.12.zip">portable <code>.zip</code></a>
</p>

<p align="center">
  🏆 <a href="https://www.sai.work/">Sai</a> <a href="https://www.simular.ai/articles/sai-tops-osworld-2-0">tops OSWorld 2.0</a>, beating GPT and Opus at lower cost (73%) &nbsp;·&nbsp;
  🏆 <a href="./gui_agents/s3/README.md">Agent S3</a> is the <a href="https://www.simular.ai/articles/agent-s3">first to surpass human performance on OSWorld</a> (72.60%)
</p>

<p align="center">&nbsp;
<a href="https://trendshift.io/repositories/13151" target="_blank"><img src="https://trendshift.io/api/badge/repositories/13151" alt="simular-ai%2FAgent-S | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/OS-Windows-blue?logo=windows&logoColor=white" alt="Windows">
  <img src="https://img.shields.io/badge/OS-macOS-black?logo=apple&logoColor=white" alt="macOS">
  <img src="https://img.shields.io/badge/OS-Linux-yellow?logo=linux&logoColor=black" alt="Linux">
  <a href="https://discord.gg/E2XfsK9fPV">
    <img src="https://dcbadge.limes.pink/api/server/https://discord.gg/E2XfsK9fPV?style=flat" alt="Discord">
  </a>
  &nbsp;&nbsp;
  <a href="https://pepy.tech/projects/gui-agents">
    <img src="https://static.pepy.tech/badge/gui-agents" alt="PyPI Downloads">
  </a>
</p>

<div align="center">
  <!-- Keep these links. Translations will automatically update with the README. -->
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=de">Deutsch</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=es">Español</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=fr">français</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=ja">日本語</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=ko">한국어</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=pt">Português</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=ru">Русский</a> | 
  <a href="https://www.readme-i18n.com/simular-ai/Agent-S?lang=zh">中文</a>
</div>

**Agent S** is an open-source computer use agent framework from [Simular](https://www.simular.ai). Give it a task in plain English. It looks at the screen and completes the task by clicking, typing, and scrolling in ordinary desktop and web apps. It runs on macOS, Windows, and Linux.

## 🥳 Updates
- [x] **2026/11/27** — Released **[Agent S v0.3.8 for macOS](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.8)** with chat attachments, contextual handoff drafts, and a redesigned floating chat.
- [x] **2026/11/27** — Released **[Agent S v0.3.7 for macOS](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.7)** with agent handoffs, inline sharing approvals, a Passwords menu, and security fixes.
- [x] **2026/11/26** — Released **[Agent S v0.3.6 for macOS](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.6)** with model pricing, OpenRouter spend, expandable prompts, and a sandbox shutdown fix.
- [x] **2026/11/26** — Released **[Agent S v0.3.5 for macOS](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.5)** with sandbox VPN support.
- [x] **2026/11/25** — Released **[Agent S v0.3.4 for macOS](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.4)** with sidebar reordering, in-app update checks, and the bundled DeepSeek Harness.
- [x] **2026/11/24** — Released **[Agent S v0.3.3](https://github.com/simular-ai/Agent-S/releases/tag/v0.3.3)** with a notarized desktop installer and fully private on-device computer use through a local sandbox and a local Ollama model.
- [x] **2026/10/20**: Released **[Agent S4](./agent_s4/README.md)** and its paper ["Evolving Agent Interfaces"](https://arxiv.org/abs/2610.28601): an autonomous computer-use scientist that evolves the interfaces its agents work through from task experience. With Qwen3.8-27B, Agent S4 sets a new open-source state of the art on OSWorld V2 at **21.3%**, 3.8 times the same model with fixed interfaces and above GPT-5.5 (13.0%) and Claude Opus 4.8 (20.6%) at a fraction of their cost. *(OSWorld V2 is scored as a strict binary pass/fail with no partial credit, so 21.3% reflects benchmark difficulty, not low reliability — see the [Agent S4 README](./agent_s4/README.md) for details.)*
- [x] **2026/10/01**: The **[Simular API](https://platform.simular.ai/)** is live. Build your always-on computer agents in a minute. Simular Platform is an autonomous computer API for building always-on agents that fit your needs. World-leading agent infrastructure, 90% token saving. [Get an API key →](https://platform.simular.ai/)

<details>
<summary>Older updates</summary>

- [x] **2026/08/28**: [Sai tops OSWorld 2.0, beating GPT and Opus with lower costs (73%)](https://www.simular.ai/articles/sai-tops-osworld-2-0) — our production computer use agent is now state of the art on the hardest desktop benchmark!
- [x] **2026/07/30**: The [Agent S3 paper "Scaling Agents for Computer Use"](https://arxiv.org/abs/2510.02250) is accepted to TMLR 2026!
- [x] **2025/12/15**: Agent S3 is the **first** to surpass human-level performance on OSWorld with an impressive score of **72.60%**!
- [x] **2025/10/02**: Released Agent S3 and its [technical paper](https://arxiv.org/abs/2510.02250), setting a new SOTA of **69.9%** on OSWorld (approaching 72% human performance), with strong generalizability on WindowsAgentArena and AndroidWorld! It is also simpler, faster, and more flexible.
- [x] **2025/08/01**: Agent S2.5 is released (gui-agents v0.2.5): simpler, better, and faster! New SOTA on [OSWorld-Verified](https://os-world.github.io)!
- [x] **2025/07/07**: The [Agent S2 paper](https://arxiv.org/abs/2504.00906) is accepted to COLM 2025! See you in Montreal!
- [x] **2025/04/27**: The Agent S paper won the Best Paper Award 🏆 at ICLR 2025 Agentic AI for Science Workshop!
- [x] **2025/04/01**: Released the [Agent S2 paper](https://arxiv.org/abs/2504.00906) with new SOTA results on OSWorld, WindowsAgentArena, and AndroidWorld!
- [x] **2025/03/12**: Released Agent S2 along with v0.2.0 of [gui-agents](https://github.com/simular-ai/Agent-S), the new state-of-the-art for computer use agents (CUA), outperforming OpenAI's CUA/Operator and Anthropic's Claude 3.7 Sonnet Computer-Use!
- [x] **2025/01/22**: The [Agent S paper](https://arxiv.org/abs/2410.08164) is accepted to ICLR 2025!
- [x] **2025/01/21**: Released v0.1.2 of [gui-agents](https://github.com/simular-ai/Agent-S) library, with support for Linux and Windows!
- [x] **2024/12/05**: Released v0.1.0 of [gui-agents](https://github.com/simular-ai/Agent-S) library, allowing you to use Agent-S for Mac, OSWorld, and WindowsAgentArena with ease!
- [x] **2024/10/10**: Released the [Agent S paper](https://arxiv.org/abs/2410.08164) and codebase!

</details>

## 🚀 Quick Start

- **[Agent S desktop apps](./app/README.md)** run computer-use agents on your own machine or on a cloud computer. Install the signed desktop app from [GitHub Releases](https://github.com/simular-ai/Agent-S/releases/latest) — [macOS `.dmg`](https://github.com/simular-ai/Agent-S/releases/download/v0.3.12/Agent-S-macOS-0.3.12-arm64.dmg) for Apple Silicon (macOS 14 or later) or the [Windows x64 installer `.exe`](https://github.com/simular-ai/Agent-S/releases/download/v0.3.12/AgentS-Windows-x64-Setup-v0.3.12.exe) — or [build the Mac app from source](./app/macos/README.md).
  - **Sandbox on This Mac** runs tools in a Linux VM. Choose Ollama for on-device inference with a local model or OpenRouter for hosted inference.
  - **This Mac** works in your apps, Terminal, and files with approvals for actions. Choose Claude Code or DeepSeek with a local Ollama model for on-device inference.
  - **Cloud Computer** works on a Sai computer or Simular Box.
- **No setup:** run [Sai](https://www.sai.work/), our production agent, on a cloud computer through the [Simular API](https://platform.simular.ai/). See the [API docs](https://platform.simular.ai/documentation) and the [workflow template gallery](https://www.simular.ai/workflow-templates).
- **On your own computer:** follow the [Agent S3 README](./gui_agents/s3/README.md).

## 📚 Agent S Versions

| Version | What it is | Docs | Paper |
|---|---|---|---|
| **Agent S4** | Evolves the tool interfaces a computer use agent works through, from its own task experience. Open-source state of the art on OSWorld V2 (21.3% with Qwen3.8-27B). | [README](./agent_s4/README.md) | [arXiv 2026](https://arxiv.org/abs/2610.28601) |
| **Agent S3** | The agent in `gui-agents` today. First to surpass human performance on OSWorld (72.60%). | [README](./gui_agents/s3/README.md) | [TMLR 2026](https://arxiv.org/abs/2510.02250) |
| **Agent S2.5** | A simpler, faster Agent S2. | [README](./gui_agents/s2_5/README.md) | — |
| **Agent S2** | A compositional generalist-specialist framework. | [README](./gui_agents/s2/README.md) | [COLM 2025](https://arxiv.org/abs/2504.00906) |
| **Agent S** | The first version: uses computers like a human, through an agent-computer interface. | [README](./gui_agents/s1/README.md) | [ICLR 2025](https://arxiv.org/abs/2410.08164) |

## 💬 Citations

If you find this codebase useful, please cite:

```
@misc{Agent-S4,
      title={Evolving Agent Interfaces}, 
      author={Saaket Agashe and Yuzhe Yang and Gonzalo Gonzalez-Pumariega and Bhuvan Chandra Koduru and Chih-Lun Lee and Jiachen Yang and Ang Li and Xin Eric Wang},
      year={2026},
      eprint={2610.28601},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.28601}, 
}

@misc{Agent-S3,
      title={The Unreasonable Effectiveness of Scaling Agents for Computer Use}, 
      author={Gonzalo Gonzalez-Pumariega and Vincent Tu and Chih-Lun Lee and Jiachen Yang and Ang Li and Xin Eric Wang},
      year={2025},
      eprint={2510.02250},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2510.02250}, 
}

@misc{Agent-S2,
      title={Agent S2: A Compositional Generalist-Specialist Framework for Computer Use Agents}, 
      author={Saaket Agashe and Kyle Wong and Vincent Tu and Jiachen Yang and Ang Li and Xin Eric Wang},
      year={2025},
      eprint={2504.00906},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2504.00906}, 
}

@inproceedings{Agent-S,
    title={{Agent S: An Open Agentic Framework that Uses Computers Like a Human}},
    author={Saaket Agashe and Jiuzhou Han and Shuyu Gan and Jiachen Yang and Ang Li and Xin Eric Wang},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2025},
    url={https://arxiv.org/abs/2410.08164}
}
```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=simular-ai/Agent-S&type=Date)](https://star-history.com/#simular-ai/Agent-S&Date)
