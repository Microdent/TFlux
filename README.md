# Zenodo upload

This branch holds only a GitHub Actions workflow that archives a commit of the artifact and uploads it into a Zenodo draft. It is not part of the artifact.

- A push to this branch or a re-run in the Actions tab runs the workflow; changes to `main` do not. It builds the archive of `COMMIT` with `git archive`, checks that the archive unpacks to the tree of that commit and uploads it into the Zenodo draft `RECORD`, replacing a file of the same name. The commit is printed in the log and the run summary and stored as the comment of the zip file. The workflow never publishes: review the draft and publish it in Zenodo.
- The settings `COMMIT`, `RECORD`, `ARCHIVE`, `PREFIX` and `TRANSFER` are at the top of [.github/workflows/zenodo.yml](.github/workflows/zenodo.yml). `COMMIT` is `main` by default, that is, the latest commit of `main` when the workflow runs; a tag or a commit hash pins a version.
- Zenodo's front end answers an nginx 500 to any upload that declares a Content-Length above 1 MiB. The workflow therefore sends the whole file in one request with chunked transfer encoding (`TRANSFER: chunked`); `TRANSFER: length` declares the size instead.
- The workflow needs the repository secret `ZENODO_TOKEN`: a Zenodo personal access token with the `deposit:write` scope.
- To upload the latest `main` again, re-run the last run in the Actions tab. For a new version of a published record, create the new version in Zenodo first, set `RECORD` to the ID of its draft and push.
