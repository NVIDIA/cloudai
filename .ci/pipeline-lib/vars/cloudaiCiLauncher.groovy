import ipp.blossom.*

def call(Map args) {
    if (args.size() != 2 || !args.githubCredentialsId || !args.leaves) {
        error "cloudaiCiLauncher takes exactly githubCredentialsId and a non-empty leaves list; got ${args.keySet()}"
    }

    def githubHelper = null
    def pipelineOverviewUrl = ""
    def sha1 = params.sha1

    if (params.githubData) {
        withCredentials([usernamePassword(credentialsId: args.githubCredentialsId,
                                          passwordVariable: 'GIT_PASSWORD',
                                          usernameVariable: 'GIT_USERNAME')]) {
            githubHelper = GithubHelper.getInstance(env.GIT_PASSWORD, params.githubData)
        }
        pipelineOverviewUrl = "${env.BUILD_URL}/pipeline-overview/"
        githubHelper.updateCommitStatus(pipelineOverviewUrl, "CI started",
                                        GitHubCommitState.PENDING)
        currentBuild.description = githubHelper.getBuildDescription()
    }

    try {
        if (params.githubData) {
            sha1 = githubHelper.getMergedSHA()
            if (!sha1) {
                error "Could not resolve the merge commit of the pull request"
            }
        }

        def branches = [:]
        for (leaf in args.leaves) {
            def job = "${env.JOB_BASE_NAME}-${leaf}".toString()
            branches[leaf] = {
                def run = build job: job, propagate: false, parameters: [
                    string(name: 'sha1', value: sha1),
                    string(name: 'githubData', value: params.githubData),
                ]
                if (run.result != 'SUCCESS') {
                    catchError(buildResult: 'SUCCESS', stageResult: 'FAILURE') {
                        error "${job} #${run.number} finished ${run.result}"
                    }
                }
            }
        }
        parallel(branches)
    } catch (Exception ex) {
        currentBuild.result = 'FAILURE'
        println ex
        throw ex
    } finally {
        if (params.githubData) {
            githubHelper.updateCommitStatus(
                pipelineOverviewUrl,
                "CI completed",
                currentBuild.resultIsBetterOrEqualTo('SUCCESS') ? GitHubCommitState.SUCCESS
                                                                : GitHubCommitState.FAILURE
            )
        }
    }
}
