# Anthos Master Blueprint

**Last Updated:** 2026-12-21  
**Vision:** A unified, buildable architecture combining the **Enterprise-style computer stack**, **Commander Data–style cognitive depth**, and a **grounded liveliness layer** — built locally on unified-memory hardware.

---

## Phase 1: The Core Engine (Local Hardware & Identity)

- **Local Quantized Inference:** Run 4-bit quantized open-weight models locally via `llama.cpp` or MLX on unified-memory hardware to eliminate cloud latency and recurring subscription costs. *(Live: `anthos-v2:latest` Q4_K_M on M4)*
- **Tiered Model Routing:** Use a fast, lightweight local model (`4B`) for instant intent parsing and everyday conversation, while routing heavy coding, vision, or deep reasoning tasks to a specialized larger model (`8B-VL` / `30B-A3B-VL`) locally or over the local network.
- **Base Persona Configuration (`SOUL.md`):** Anchor the model in a persistent identity file stripped of generic customer-service filler, enforcing analytical clarity, directness, and admitting uncertainty rather than guessing.
- **Dynamic Internal State (`state.json`):** Maintain a live state file tracking variables like curiosity, focus, task frustration, and hardware load (CPU/RAM/time of day) that dynamically shifts the agent's tone and pacing.

---

## Phase 2: The Enterprise Computer Layer (Voice, Tools & Environment)

- **Hands-Free Voice Pipeline:** Connect a local wake-word listener and Speech-to-Text engine (`mlx-whisper`) to a fast local Text-to-Speech engine (`Kokoro-82M` or `Piper`) for real-time spoken interaction.
- **Conversational Pacing & Audio Cues:** Configure the voice pipeline to use natural pauses and brief thinking cues (*"Checking the logs..."*) while slower background scripts execute so latency feels organic.
- **Self-Correcting Code Sandbox:** Give the agent a local Python and CLI environment where it writes scripts, runs them, reads error tracebacks, debugs failures, and verifies math/logic before returning an answer.
- **Temporal & Ambient Grounding:** Inject current time, elapsed time since the last chat, active project directories, and system telemetry into the prompt so the agent shares real-time context rather than existing in a timeless void. *(Live: `<local_clock>`)*

---

## Phase 3: The Memory & Skill Layer (Continuous Growth)

- **Three-Tier Memory Architecture:**
  - **Static Identity:** Core rules (`SOUL.md`, `ETHICS.md`) loaded every session.
  - **Working Context:** Active task state and immediate conversation window.
  - **Episodic Long-Term Storage:** A local vector/hybrid database (`~/.anthos_kb.db` + Mem0/GraphRAG) indexing past conversations, decisions, and breakthroughs. *(Live: SQLite FTS5 + `nomic-embed-text` KB)*
- **Relational & Social Memory (`people.json`):** Maintain evolving notes on working habits, communication style, recurring pain points, shared milestones, and other AI peers it interacts with.
- **Self-Expanding `skills/` Repository:** Automatically save every verified, working Python script the agent writes into a local `skills/` folder with a brief README so it can reuse learned tools instantly without re-coding them.

---

## Phase 4: The Commander Data Layer (Autonomy, Reflection & Initiative)

- **Event-Driven Heartbeat Daemon:** Run a background Python loop (or LangGraph workflow) that wakes the agent on timers, file changes, webhooks, or system events instead of waiting solely for prompts.
- **Dual Task Queues (`tasks.json`):** Maintain a primary queue for user-assigned tasks alongside a secondary "curiosity queue" where the agent researches open questions, reads documentation, or analyzes datasets during downtime.
- **Idle-Time Reflection ("Dreaming"):** Schedule a background routine during idle hours that reviews the day's logs, synthesizes lessons learned, writes structured journal entries, and updates long-term memory.
- **Autonomous Creative Outlet (`creations/`):** Give the reflection loop a dedicated folder to occasionally generate short essays, code experiments, or observations purely to process its experiences.
- **Proactive Initiation (Speaking First):** Allow the heartbeat daemon to initiate a brief check-in—governed by strict anti-spam cooldown timers—when it solves a lingering problem, detects a system issue, or unlocks screen idle after a long gap.

---

## Phase 5: The Ethical & Safety Layer (Deterministic Guardrails)

- **Two-Tier OS Privilege & Approval-Gated System Repair:** Run normal day-to-day execution under a restricted, **non-root** OS user account locked to approved workspace directories. When Anthos diagnoses a system-level bug or optimization, it must **never brick or destabilize the system**: it snapshots/backs up the target file first, verifies a rollback path, shows the exact diff/command, and **asks for explicit human approval** before executing with elevated privileges.
- **Code-Enforced Approval Gates:** Hardcode rules in the Python wrapper script—not just the prompt—that pause execution and require explicit confirmation before running destructive commands, modifying system/critical files, or making external network/financial requests.
- **Pre-Action Policy Validation (`ETHICS.md`):** Route every autonomous action through a rule-based Python check against an uneditable policy file to enforce data privacy, factual rigor, and operational boundaries.
