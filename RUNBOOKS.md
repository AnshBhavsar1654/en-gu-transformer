# Cloud Run runbook

The translator runs on Cloud Run. Every push to `main` runs [cd.yml](.github/workflows/cd.yml): CI, then an image
in GitHub Container Registry, which is copied to Artifact Registry and deployed. The last step checks that `/info`
reports the pushed commit. If a new revision fails its `/ready` startup probe, Cloud Run keeps serving the
previous one.

| | |
|---|---|
| Project / region / service | `vertex-488620` / `us-central1` / `en-gu-demo` |
| URL | https://en-gu-demo-528862186397.us-central1.run.app (public), short link https://anshbhavsar1654.github.io/en-gu-transformer |
| GitHub auth | Workload Identity Federation, limited to this repository's `main` branch. No stored key |
| Deployer | `en-gu-deploy@`: `run.developer` on the service, `artifactregistry.writer` on the repository, `serviceAccountUser` on the runtime account |
| Runtime | `en-gu-runtime@`: no project roles. The model downloads from Hugging Face at startup |

The short link is [site/index.html](site/index.html), published by [pages.yml](.github/workflows/pages.yml).

## Cost controls

- Scales to zero. At most one instance handles one request at a time, with a 60 s request timeout. CPU is billed
  only during requests, and startup CPU boost is off. Worst case is one instance kept busy all month.
- A Cloud Run spend-cap budget of INR 100 a month, plus a project-wide alert budget of INR 100.
- The Artifact Registry cleanup policy ([cleanup-policy.json](deploy/gcp/cleanup-policy.json)) keeps the three
  newest images and deletes older ones after a day. A revision can't be rolled back once its image is deleted.
- Feedback is stored in `/tmp`, so it is lost whenever the instance is replaced.
- No scheduled probes. If you set `PRODUCTION_API_URL`, `monitoring.yml` starts one cold instance a day.

## Rollback and emergency stop

```bash
gcloud run revisions list --service en-gu-demo --project vertex-488620 --region us-central1
gcloud run services update-traffic en-gu-demo --to-revisions REVISION=100 --project vertex-488620 --region us-central1
```

The next push to `main` routes all traffic back to the latest revision. To roll back permanently, revert the commit.

Emergency stop: `gcloud run services delete en-gu-demo --project vertex-488620 --region us-central1`.
Registry storage is billed until the images are deleted too.

## Monitoring

Logs:

```bash
gcloud run services logs read en-gu-demo --project vertex-488620 --region us-central1 --limit 100
```

Drift report from production traffic (the API logs structured JSON events, which Cloud Logging stores as
`jsonPayload`):

```bash
mkdir -p artifacts/monitoring
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="en-gu-demo" AND jsonPayload.schema=1' \
  --project vertex-488620 --freshness 7d --format json > artifacts/monitoring/traffic.json
python -m en_gu.drift report --logs artifacts/monitoring/traffic.json
```

Cloud Logging keeps logs for 30 days by default. The golden-set job in `monitoring.yml` runs only if the
`PRODUCTION_API_URL` repository variable is set.

## Service or output regression

Errors, slow responses, or degenerate output.

1. Check `/ready` and `/info`, and that `build` is the expected commit.
2. Read the logs (above) for exceptions and slow requests.
3. If the latest deploy caused it, roll back (above) and fix forward on `main`.

## Input drift

1. Generate the drift report (above) and see which features moved.
2. If users are sending a new kind of text, add similar examples to the next training run. Otherwise, no action.

## Golden-set failure

The daily canary scored below the floor in [golden-baseline.json](monitoring/golden-baseline.json) or couldn't
reach the API.

1. Open the failed `Production monitoring` run and its `golden-set-result` artifact.
2. If the API was unreachable, treat it as a service regression. If quality dropped after a deploy that changed
   the model, roll back.

## Missing monitoring results

The scheduled job hasn't published results. Check that `PRODUCTION_API_URL` is still set and that recent
`Production monitoring` runs aren't failing or skipped.
