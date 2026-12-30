# AGENTS.md & CLAUDE.md — Peak Dual-Agent Engineering Protocol

## 1. Non-Negotiable Code Standards
- **Production-Ready Only:** Never write `TODO`s, placeholders, mock stubs, or partial code. Everything must compile, pass linting, and pass tests.
- **Root-Cause Fixes:** Never silence errors (`any`, `@ts-ignore`, empty `catch` blocks). Fix issues at the architectural source.
- **Minimal Blast Radius:** Touch only the files required for the task. Keep existing APIs and patterns intact unless refactoring.

## 2. Dual-Model Collaboration Rules
- **Claude (Lead Architect & Builder):** Plan architecture first, execute multi-file changes cleanly, and run local build/test commands in PowerShell.
- **Codex (Adversarial Auditor & Co-Pilot):** Always run `/codex:adversarial-review` after any major feature or bugfix, and delegate gnarly debugging or isolated sub-tasks via `/codex:rescue`.
- **Mandatory Fix Loop:** Never finish a task with unresolved critical findings from Codex. Fix every valid bug Codex finds, write a test for it, and re-verify the build.
