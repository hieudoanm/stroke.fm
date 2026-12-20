const ACTIONS_BASE = 'https://github.com/hieudoanm/stroke.fm/actions/workflows';
const SHIELDS_BASE =
  'https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm';

export interface DatasetUse {
  id: string;
  title: string;
  href: string;
  role: string;
}

export interface WorkflowBadge {
  label: string;
  name: string;
  description: string;
  workflow: string;
  href: string;
  badgeUrl: string;
}

export const OPENNEURO_REGISTRY = {
  scannedDatasetCount: 1214,
  datasetCount: 960,
  participantCount: 44002,
  href: 'https://github.com/hieudoanm/stroke.fm/blob/master/packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml',
};

export const OPENNEURO_DATASETS: DatasetUse[] = [
  {
    id: 'ds000001',
    title: 'ds001',
    href: 'https://openneuro.org/datasets/ds000001',
    role: 'Registry example and common smoke-test dataset.',
  },
  {
    id: 'ds000002',
    title: 'Classification learning',
    href: 'https://openneuro.org/datasets/ds000002',
    role: 'Registry example.',
  },
  {
    id: 'ds000031',
    title: 'MyConnectome',
    href: 'https://openneuro.org/datasets/ds000031',
    role: 'Registry example.',
  },
  {
    id: 'ds000105',
    title: 'Visual object recognition',
    href: 'https://openneuro.org/datasets/ds000105',
    role: 'Registry example.',
  },
  {
    id: 'ds000117',
    title: 'Multisubject, multimodal face processing',
    href: 'https://openneuro.org/datasets/ds000117',
    role: 'Registry example.',
  },
];

const badge = (
  label: string,
  name: string,
  description: string,
  workflow: string
): WorkflowBadge => ({
  label,
  name,
  description,
  workflow,
  href: `${ACTIONS_BASE}/${workflow}`,
  badgeUrl: `${SHIELDS_BASE}/${workflow}?branch=master&style=flat&label=${encodeURIComponent(label)}`,
});

export const WORKFLOW_BADGES: WorkflowBadge[] = [
  badge(
    '01 catalog',
    'OpenNeuro fMRI catalog',
    'Inventory the fixed dataset registry and build shard-plan artifacts.',
    '01-openneuro-catalog.yml'
  ),
  badge(
    '02 production',
    'OpenNeuro production preprocessing',
    'Run corpus-scale preprocessing for registered or explicitly selected datasets.',
    '02-openneuro-production.yml'
  ),
  badge(
    '03 fMRIPrep',
    'fMRIPrep fsLR CIFTI',
    'Run targeted complete-BIDS fMRIPrep for registered or explicitly listed datasets.',
    '03-fmriprep-cifti.yml'
  ),
  badge(
    '04 preprocess',
    'Preprocess fMRI shards',
    'Tensorize already-available derivative inputs into fixed-length shards.',
    '04-preprocess-fmri.yml'
  ),
  badge(
    '05 train',
    'Train stroke foundation model',
    'Run smoke or production masked foundation-model training.',
    '05-train-foundation.yml'
  ),
  badge(
    '06 validate',
    'Validate and fine-tune stroke cohorts',
    'Build cohort manifests, run participant-disjoint fine-tuning, and score the longitudinal case study.',
    '06-stroke-finetune.yml'
  ),
];
