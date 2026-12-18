# CloudAI Jenkins pipelines

Blossom Jenkins pipelines for CloudAI. Each pipeline gets its own subfolder of
the `CloudAI` Jenkins folder and its own job prefix:

| Pipeline | Jenkins jobs | Trigger |
| --- | --- | --- |
| CI | `CloudAI/CI/cloudai-ci*` | `/build` comment on a pull request |
| Release | `CloudAI/cloudai-release` | Started by hand for a release ref |

A new pipeline `<name>` follows the same scheme: `CloudAI/<Name>/` and the
`cloudai-<name>` prefix.

| File | Role |
| --- | --- |
| `proj_jjb.yaml` | Job definitions, applied with `jenkins-jobs update` |
| `Jenkinsfile` | Runs one ci-demo matrix; reports commit status when started for a PR |
| `Jenkinsfile.launcher` | CI pipeline launcher; runs the leaf jobs in parallel |
| `pipeline/<leaf>_matrix.yaml` | The stage one leaf job runs |
| `pipeline/release_matrix.yaml` | Every stage of the release job |
| `dockerfiles/` | The antivirus image the release job builds |
| `header-check.yml` | Copyright-header policy for `header_check.py` |

## CI pipeline

Resulting jobs, in `CloudAI/CI`: the launcher `cloudai-ci` and one leaf job
`cloudai-ci-<leaf>` per matrix in `pipeline/`.

### Flow

`.github/workflows/blossom-ci.yml` authorizes the requester, runs Blossom's own
vulnerability scan, then triggers the launcher via the `CI_SERVER` secret
(`<jenkins-url>@cloudai-ci`). The launcher resolves the PR merged into its base
branch to one commit and starts every leaf job on it in parallel. Each leaf
reports its own `cloudai-ci-<leaf>` commit status on the PR, which is where a
failure shows. The launcher closes `blossom-ci`, the status the workflow leaves
pending, and fails it only if dispatching breaks. A failed leaf can be re-run
on its own in Jenkins (same parameters); its status then updates the PR.

### Stages

One leaf job per stage, each with its own matrix in `pipeline/`:

| Leaf job | Stage |
| --- | --- |
| `cloudai-ci-copyright` | **Check copyrights** — `header_check.py` against `header-check.yml`, limited to files touched this calendar year. |
| `cloudai-ci-secrets` | **Secret scan** — `secret_scan.py` over the working tree. |
| `cloudai-ci-coverity` | **Coverity scan** — `--all-security`; fails on any reported defect. |
| `cloudai-ci-coverage` | **Coverage** — `pytest --cov`. Containers run as root, so the two permission-sensitive tests are run separately with their exit code inverted. |

Blackduck and the antivirus scan stay in the release pipeline: Blossom already
Blackducks the PR before this pipeline starts, and the antivirus stage only
acts on published release tarballs.

GitHub Actions (`.github/workflows/ci.yml`) still owns linting, type checking,
the docs build and the install smoke test.

## Release pipeline

`CloudAI/cloudai-release` scans a CloudAI ref before it ships. Start it
by hand with:

| Parameter | Meaning |
| --- | --- |
| `CLOUDAI_VERSION` | Black Duck version. `vX.Y.Z` (with or without the `v`, any suffix) is filed under `vX.Y.beta`; other values are used as given; empty falls back to `sha1`. |
| `sha1` | Ref to scan, usually the release tag. The job runs the pipeline that ref carries, so the ref must include it: any tag cut after the pipeline moved here. |

The job keeps the path it had while its definition lived in Mellanox/cloudaix,
outside the `CloudAI/<Name>/` scheme.

The one job runs every stage from `pipeline/release_matrix.yaml`: copyright
check, Black Duck scan and reports, secret scan, Coverity scan, coverage, and,
for release tags only, an antivirus scan of the GitHub release tarball. The
result is mailed to whoever started the run.

The Coverity image comes from IL Artifactory
(`sw-nbu-swx-hpcx-docker-local/tools/x86_64/`). The job builds the antivirus
image from `dockerfiles/Dockerfile.antivirus` and pushes it there as
`tools/x86_64/cloudai-antivirus` when its tag is missing.
Black Duck runs on the DevOps `toolbox/blackduck_reports` image, which has no
token of its own: the job passes `cloudai-blackduck-token` to the scan and the
report.

## Changing CI

Everything the leaf jobs do lives in their matrices, so changing what an
existing leaf runs is an ordinary pull request. Only three things need
Jenkins-side action, and all are one-time:

1. `jenkins-jobs update .ci/proj_jjb.yaml` to create or update the jobs. A new
   leaf needs this: add `pipeline/<leaf>_matrix.yaml`, list the leaf under
   `jobs` in `proj_jjb.yaml` and in `Jenkinsfile.launcher`, then update.
2. installing credentials
3. adding namespace egress rules when a stage needs a new host

Do not edit the jobs through the Jenkins web UI — changes are overwritten on
the next update.

### Internal Python dependencies

Projects that enable internal coverage set `ci_internal=true` and
`ci_internal_index_url` in their Jenkins job configuration. They declare an
`internal` optional extra in `pyproject.toml`. The coverage job installs it
using the `nvidia-artifactory-pypi` Jenkins credential and includes tests
excluded by the project's default pytest options. The public CloudAI job does
not enable that step. The credentialed install can run dependency build code;
only run it for revisions trusted to access that credential.
