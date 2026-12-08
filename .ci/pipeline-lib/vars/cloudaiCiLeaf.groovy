import ipp.blossom.*

def call(Map args) {
    if (args.size() != 1 || !args.githubCredentialsId) {
        error "cloudaiCiLeaf takes exactly one argument, githubCredentialsId; got ${args.keySet()}"
    }

    def matrix = new com.mellanox.cicd.Matrix()
    def githubHelper = null
    def pipelineOverviewUrl = ""

    if (params.githubData) {
        withCredentials([usernamePassword(credentialsId: args.githubCredentialsId,
                                          passwordVariable: 'GIT_PASSWORD',
                                          usernameVariable: 'GIT_USERNAME')]) {
            githubHelper = GithubHelper.getInstance(env.GIT_PASSWORD, params.githubData)
        }
        pipelineOverviewUrl = "${env.BUILD_URL}/pipeline-overview/"
        githubHelper.updateCommitStatus(pipelineOverviewUrl, "CI started",
                                        GitHubCommitState.PENDING, env.JOB_BASE_NAME)
        currentBuild.description = githubHelper.getBuildDescription()
    }

    try {
        matrix.main()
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
                                                                : GitHubCommitState.FAILURE,
                env.JOB_BASE_NAME
            )
        }
    }
}
