# Cloud Run deployment

Every push to `main` runs [cd.yml](../../.github/workflows/cd.yml): CI, then a GHCR image, then the amd64 image
copied to Artifact Registry and deployed to Cloud Run. The last step checks that `/info` reports the pushed commit.
If a new revision fails its `/ready` startup probe, Cloud Run keeps serving the previous one.

| | |
|---|---|
| Project / region / service | `vertex-488620` / `us-central1` / `en-gu-demo` |
| URL | https://en-gu-demo-528862186397.us-central1.run.app (public) |
| GitHub auth | Workload Identity Federation, limited to this repo's `main` branch. No stored key |
| Deployer | `en-gu-deploy@`: `run.developer` on the service, `artifactregistry.writer` on the repository, `serviceAccountUser` on the runtime account |
| Runtime | `en-gu-runtime@`: no project roles. The model downloads from Hugging Face at startup |

## Cost controls

- Scales to zero. Max one instance, one request at a time, a 60 s request timeout, CPU billed only during requests,
  and no startup CPU boost. Worst case is one instance kept busy all month.
- A Cloud Run spend-cap budget of INR 100 a month, plus a project-wide alert budget of INR 100.
- The Artifact Registry cleanup policy ([cleanup-policy.json](cleanup-policy.json)) keeps the three newest images
  and deletes older ones after a day. Older revisions cannot be rolled back once their image is gone.
- Feedback is stored in `/tmp`, so it is lost whenever the instance is replaced.
- No scheduled probes. If you set `PRODUCTION_API_URL`, `monitoring.yml` starts one cold instance a day.

## Manual operations

```powershell
# Roll back to an earlier revision
gcloud run revisions list --service en-gu-demo --project vertex-488620 --region us-central1
gcloud run services update-traffic en-gu-demo --to-revisions REVISION=100 --project vertex-488620 --region us-central1
# The next push to main routes all traffic back to the latest revision.

# Emergency stop: delete the service. Registry storage is billed until the images are deleted too.
gcloud run services delete en-gu-demo --project vertex-488620 --region us-central1
```
