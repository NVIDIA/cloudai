---
name: pr-management
description: Maintain PR metadata when creating or updating a PR and after each push to a branch with an open PR.
---

# Maintain a PR

- Create a draft when asked to open a PR. Mark it ready only on request.
- After each authorized push, find the open PR for that repository and head branch. If none exists, finish unless the user asked to create one.
- Compare the PR with the final diff and check CI on the new head. Update only stale metadata, preserving accurate user edits and the PR’s draft or ready state.

## Title and body

Use the repository template and contributor guide. Give the title a component and a change (for example, `[MegatronRun] Metric observations`). Summarize what changed and why. Mention implementation details only when they help the reviewer.

For bug fixes, explain the failure mechanism and its origin: a regression, a pre-existing defect exposed by new coverage or usage, or an upstream dependency change. Distinguish what introduced the bug from what revealed it, and link the introducing change or dependency version when verified. State uncertainty when the origin is unknown rather than guessing.

In the test plan, list `CI` for routine automated checks. When `CI` is listed, do not also list checks already covered by it, including focused pytest runs, linting, or pre-commit checks. Add bullets only for verification beyond CI, distinct manual results, material failures, or coverage gaps. Keep commands and setup details when needed to reproduce a result. For example:

- CI
- Manual Slurm import completed in 34 seconds with a 20-minute limit.

Reserve Additional Notes for breaking changes or critical nuances reviewers or users must know. Routine recovery tips, implementation details, and statements that no migration is needed do not belong here. Otherwise use `N/A`.

## Labels and assignee

- Apply existing repository labels to the main change using their definitions. Flag stale labels after a scope change. Preserve existing labels unless asked to remove them, and create labels only on request.
- Apply `compatibility-change` when users must account for a changed contract or behavior during an upgrade. A bug fix that restores intended behavior or recovers missing output does not require this label by itself; identify an actual compatibility impact before applying it.
- Preserve assigned users. If the PR is still unassigned when updating it, assign its author by GitHub login when available.
