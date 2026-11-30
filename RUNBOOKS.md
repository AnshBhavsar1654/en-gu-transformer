# Oracle VM deployment

This deployment uses one VM, Docker Compose, and Caddy for HTTPS. Nothing in
CI/CD provisions resources or calls a cloud provider API. Image publication
remains in GitHub Container Registry. The optional public model download remains
on Hugging Face; app hosting does not use it.

## Provision the VM

In your Oracle account, create an Always Free eligible Ubuntu Ampere A1 VM in
your home region, within the allowance shown in your console. Check the cost
estimate and eligibility before creation. Free capacity is not guaranteed.
Save your SSH private key locally. Allow SSH only from your IP in OCI ingress
rules, and TCP 80/443 from the internet. Apply equivalent host firewall rules
while keeping SSH accessible. Do not expose ports 8000, 3000, or 9090 publicly.

Install Docker Engine and the Compose plugin using Docker's Ubuntu instructions:
https://docs.docker.com/engine/install/ubuntu/
Verify with sudo docker version and sudo docker compose version.

## Deploy

1. Clone the repository on the VM and enter its directory.
2. Place your self-contained checkpoint at models/best.pt. You can transfer it
   over SSH, or download the existing public checkpoint:

   ```bash
   mkdir -p models
   curl -fL --retry 3 https://huggingface.co/ansh164/english-gujarati-transformer/resolve/main/best.pt -o models/best.pt
   ```

3. Point a hostname's DNS A record at the VM's public IP.
4. Copy .env.oracle.example to .env.oracle. Set DOMAIN to that hostname and
   EN_GU_IMAGE to a successful CD image's full commit SHA tag. For a private GHCR
   package, authenticate Docker first using a token with read:packages.
5. Start the standalone production stack:

   ```bash
   sudo docker compose --env-file .env.oracle -f compose.oracle.yml pull
   sudo docker compose --env-file .env.oracle -f compose.oracle.yml up -d
   curl -f https://YOUR_HOSTNAME/ready
   ```

6. Open the HTTPS homepage and test translation, copy, feedback, and /info.
   Caddy obtains certificates once DNS resolves and ports 80/443 are reachable.
   A public domain/hostname is needed for this configuration.

ARM64 image publication is configured in CD. Its first successful build is the
compatibility check for the pinned PyTorch wheel on Oracle Ampere. If it fails,
resolve the wheel availability before deployment; no ARM build has been verified
locally.

## Update and rollback

Record the previous EN_GU_IMAGE before updating. Change it to the new SHA tag,
then run pull and up -d again. Verify /ready and /info and test a translation.
To roll back, restore the previous image tag and repeat. Keep checkpoints
compatible with both images or restore the matching checkpoint as well.
This single-VM update can briefly interrupt service.

## Persistence and monitoring

Feedback and Caddy certificates live in named volumes. Do not use down -v
unless intentionally deleting them. Back up feedback with SQLite's backup API
or while the API is stopped, and store backups off the VM.

View logs with:
```bash
sudo docker compose --env-file .env.oracle -f compose.oracle.yml logs --tail 100 api
```

For drift analysis, export API logs and run the existing report command:
```bash
mkdir -p artifacts/monitoring
sudo docker compose --env-file .env.oracle -f compose.oracle.yml logs --no-log-prefix api > artifacts/monitoring/traffic.log
python -m en_gu.drift report --logs artifacts/monitoring/traffic.log
```
Logs rotate, so export regularly to preserve the desired analysis window.
The GitHub golden-set monitoring job can target this VM by setting
PRODUCTION_API_URL to its HTTPS URL. GCP log retrieval has been removed.

## Existing external resources

Removing repository files does not delete resources already created in any
cloud account. If you previously provisioned services elsewhere, inspect and
delete unused resources in that account separately. No account resources were
changed by this repository migration.
