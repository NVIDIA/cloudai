---
name: cloudai-docs-contribution
description: Write, edit, or review CloudAI documentation, including Fern pages, README.md, release notes, and docstrings.
---

# CloudAI docs contribution

## Writing

For a new guide, landing page, or substantial rewrite, read [the editorial guide](references/writing.md).

- Write for the intended reader, not the PR reviewer. User docs explain how to use CloudAI;
  implementation and packaging details belong only where they help the reader's task.
- Describe behavior in the revision being documented. Keep PR stages, roadmap promises and proof-of-concept
  narration out of product docs; put change history in release notes.
- Explain supported behavior rather than listing everything not implemented. Deliberate product scope is not
  a known issue. Include constraints when readers need them to use the feature correctly.
- Cut obvious benefits, boilerplate introductions and sentences that repeat the heading. Be concise without
  becoming cryptic: distinguish test cases, iterations and DSE steps instead of calling everything a "run".
- Extend the relevant page and link existing explanations instead of duplicating them. Keep usage instructions,
  reference details and implementation rationale distinct; no new page hierarchy for a small feature.
- Prefer a small concrete example over vague prose. Show the actual option, input or output and explain its
  meaning; don't turn examples into exhaustive schemas or invent behavior to make an explanation sound complete.
- Follow the [contributor guide's docstring rules](../../../CONTRIBUTING.md#development-and-coding-standards).
  For an unclear transformation, a short input/output example can explain the behavior.
- Check the rendered result when changing docs: list nesting, code blocks and links can look correct in source
  but fail in the published page.

## Fern workflow

- Preserve prose during migrations. Author `doc/**/*.mdx` with lowercase, hyphenated filenames;
  keep the root README separate. Navigation: `fern/dev.yml` at each version’s pinned commit; site settings: `fern/docs.yml`.
- Update navigation and incoming links when moving pages. Use base-path-free links such as `/user-guide`; Fern adds the site prefix. Unversioned links target default stable.
- Generate only Pydantic field tables: models in `fern/reference.yml`, generator in `doc/generate_reference.py`.
  Include with `<Markdown src="/generated/<filename>.mdx" />`; never hand-edit `fern/generated/`.
  Author other references manually. Use introspection, not regex conversion; keep tooling minimal.
- Pre-commit regenerates references; stage its changes and retry. For explicit regeneration: `make -C doc reference`.
- Preview: `make -C doc preview` (Python 3.14, uv, Node.js 24); retain the legacy renderer, without rendering tests.

For deployment work only, read [publishing instructions](../../../doc/publishing.md).
