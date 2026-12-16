---
name: cloudai-code-contribution
description: Implement a feature, bug fix, or refactor affecting CloudAI behavior or interfaces, or add or revise regression tests.
---

# Code contribution

- Check imports and docstrings against the [coding standards](../../../CONTRIBUTING.md#development-and-coding-standards). Before handing off, check the diff for unrelated formatting, renames, or cleanup.
- Keep imports at module scope. Do not add a function-level import to avoid a circular import: import from the module that defines the symbol, or move the code. Function-level imports are only for the existing lazy-loading mechanisms.
- Do not add `__init__.py` to a new test directory. Pytest does not need it, as long as the test file name is not used in another test directory.
- Trace the affected interface (Python API, TOML, generated command, or result file). Include callers who supply their own configs or extensions. Identify who owns the state.
- When starting a feature or changing its expected behavior, briefly state how you’ll verify it. On follow-up edits, reuse the existing plan and call out only what changes. For a bug, reproduce the failure when practical.
- Reuse the existing representation and extension point where they fit. Introduce another type when it has a distinct owner, lifetime, or invariant. Keep standard interfaces usable by their current callers.
- Automated tests cover CloudAI framework Python code only. Do not add automated tests for Bash scripts or workload runtime Python code. Verify runtime changes manually when practical and report the result or coverage gap.
- Extend the closest existing test or fixture within that scope. Add a case when it catches a distinct regression. Exercise the normal entry point and report what ran, what it showed, and any claim that still needs a live workload.
