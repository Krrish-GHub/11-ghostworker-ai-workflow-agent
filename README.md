# 11 — GhostWorker: AI That Learns Repetitive Computer Tasks

## Preview

![11-ghostworker-ai-workflow-agent preview](assets/preview.png)

**Domain:** Autonomous Agents / Computer Vision / Workflow Automation  
**Stack:** Python, Pillow Computer Vision Element Grounding, Playwright & Multimodal LLM adapter architecture.

## Capabilities
- **Screen Element Understanding:** Extracts normalized RGB, edge-energy, and spatial signatures from UI regions.
- **Workflow Learning from Demonstrations:** Compiles user actions into parameterized automation steps with visual + semantic anchors.
- **Batch Execution:** Replays learned workflows across multi-row records.
- **UI Drift Detection & Self-Healing:** Detects moved/renamed elements between `v1` and redesigned `v2` interfaces and re-grounds targets automatically.

## Quickstart
```bash
python3 test_project.py
python3 server.py
```
Open `http://127.0.0.1:8011` in your browser.
