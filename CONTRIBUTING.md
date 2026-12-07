# CloudAI OSS Contribution Guidelines
Welcome to the CloudAI project! This document outlines the procedures and standards for contributing to the CloudAI source code. Adherence to these guidelines ensures code quality, readability, and maintainability. We look forward to your contributions!

## Documentation

See [Documentation](doc/readme.md) for authoring, publishing, and local preview instructions.

## Contribution Process
### Identifying the Feature or Fix
Contributors looking to add features or fixes are encouraged to reach out to the team by creating issues on the project's issue tracker. This step ensures that efforts are not duplicated and that the proposed changes align with the project's goals. Please communicate with the main developers before starting work to avoid the potential for your PR not being accepted.

### Development and Coding Standards
Adhering to coding standards is crucial for maintaining the quality of the CloudAI codebase. Here are the guidelines you should follow:

- **Code Formatting and Style:**
  - Follow PEP 8 and prefer the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) where the repository leaves a choice. Match the surrounding code.
  - Use four spaces and the line length configured by Ruff in `pyproject.toml` (120 characters).
  - Avoid `assert` in production code.
  - All Python codes should have the license header. There should be a single blank line after the header if it is an import line. If there are no import statements and a class definition appears directly, there should be two blank lines.
  - There should be two blank lines between class definitions.
  - Use Google style for docstrings to ensure consistency and readability.
  - Use isort to automatically sort the packages, ensuring consistency.
  - There should be no trailing spaces or blank lines at the end of files.

- **Python imports**
  - Use full package paths and import modules or packages, as in `import pathlib` followed by `pathlib.Path`.
    Use `from package import module` when the qualified module name is unwieldy. Direct symbol imports from
    `typing`, `collections.abc`, and `typing_extensions` follow the Google style exceptions.
  - Direct symbol imports from CloudAI modules are allowed. Import public core APIs through `cloudai.core`,
    as in `from cloudai.core import TestScenario`, and respect import-linter boundaries. Relative imports are
    allowed within CloudAI packages that already use them.
  - Put imports at the top of the module. Keep type-only imports in a module-level `if TYPE_CHECKING:` block.
    Use `cloudai.util.lazy_imports` where heavy or optional dependencies need deferred loading. Reserve
    function- and method-level imports for the implementation of CloudAI's existing lazy-loading mechanisms.

- **Branch and Commit Guidelines:**
  - Create a branch in the main repository for your work. The branch should be deleted once it is merged.
  - If you need to work on another branch that someone has implemented but not merged to the main branch, checkout that branch first and create a new branch on it. Do not copy and paste files; we lose all commit histories with this approach.
  - Commit messages should be readable and understandable. Avoid vague messages like "bugfix" or "feature." Commit messages should provide sufficient information for reviewers.
  - Aim for multiple small commits rather than a large one for easier code reviews and rebasing.

- **Linting and Testing:**
  - Ensure your changes pass the pre-commit checks defined in `.pre-commit-config.yaml`.
  - Install and run pre-commit hooks locally:
    ```bash
    uv sync --extra dev
    uv run pre-commit install
    uv run pre-commit run --all-files
    ```

  - Whenever you create a new Python file under the cloudai directory, you must create a mirror of the file in the tests directory with the prefix `test_`. Otherwise, linting will fail.

- **Signing Your Work:**
  - We require all contributors to sign off on their commits, certifying that the contribution is their original work or that they have rights to submit it under a compatible license. Any contribution which contains commits that are not Signed-Off will not be accepted.
  - To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:
  ```bash
  $ git commit -s -m "Add cool feature."
  ```
  This will append the following to your commit message:
  ```
  Signed-off-by: Your Name <your@email.com>
  ```
  - Full text of the DCO:
  ```
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
    1 Letterman Drive
    Suite D4700
    San Francisco, CA, 94129

    Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed.
  ```

  ```
    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or

    (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or

    (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.

    (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.
  ```

### Pull Request (PR) Creation
- Keep the diff focused on the requested behavior. Put unrelated formatting, renames, and cleanup in a separate change.
- Create a pull request on GitHub for your changes. If your code has not been tested, mark the PR as a draft.
- Follow the pull request template, which includes fields for summary and test plan. Ensure your PR has a readable and understandable subject, avoiding generic titles like "bugfix" or "feature1."
- Summarize the resulting behavior. List `CI` for routine checks, then give any distinct manual results, material failures, or coverage gaps. Include reproduction details when useful.
- Apply `compatibility-change` for upgrade-relevant changes to configs, the CLI, integration APIs, or outputs, including changes in behavior for configs that still parse. This label feeds the release changelog. In Additional Notes, identify affected users, describe the old and new behavior, and explain any migration.
- Contributors are responsible for rebasing their branch if the main branch has been updated while they are working on their branch.
- Ensure that all pipeline stages pass without any error. In case of failure, check the pipeline stage output and update your code accordingly.

Thanks in advance for your patience as we review your contributions; we do appreciate them!
