# GitHub Actions setup

## Hosted jobs

No setup is required for CI or a limited catalogue smoke run. The scheduled catalogue workflow can
take a long time because OpenNeuro file trees are large; use workflow-dispatch inputs to cap the
number of datasets while validating the pipeline.

## Self-hosted production runners

Register runners with these labels:

```text
self-hosted,linux,x64,gpu,large-storage
```

Recommended minimum for preprocessing shards:

- 32-64 CPU cores per concurrent fMRIPrep dataset
- 128-256 GB RAM
- 8-20 TB NVMe or a mounted object-storage cache
- Docker and permission to pull `nipreps/fmriprep` images
- enough scratch space for both raw BIDS input and fMRIPrep work directories

fMRIPrep requires a valid FreeSurfer license. Encode it without printing it locally:

```bash
base64 -i license.txt | pbcopy   # macOS example
```

Then store the copied text as the GitHub Actions secret `FREESURFER_LICENSE_B64`.

Recommended production training/validation capacity:

- one or more modern data-center GPUs matched to the selected model preset
- fast parallel filesystem or object-store cache
- PyTorch-compatible NVIDIA drivers and CUDA runtime
- enough local/mounted storage for tensor shards, checkpoints, manifests, and validation outputs

GitHub-hosted runners are deliberately used only for unit tests, metadata indexing, and tiny synthetic
smoke runs. They are not represented as a practical foundation-model training or cohort-validation platform.

## Object storage

Artifacts expire and are poorly suited to terabyte-scale corpora. Set `DATA_BUCKET_URI` to a bucket
prefix, for example `s3://example-bucket/stroke-fm`, and configure cloud credentials as secrets.
The workflows keep local checkout paths small and synchronize only the shard currently being
processed.

## Security

Do not commit dataset-derived data, cloud credentials, or a FreeSurfer license. Put secrets only in
GitHub Actions secrets. Review dataset licences before copying derivatives into shared storage.
