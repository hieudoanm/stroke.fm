import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import OperationsSection from '../OperationsSection';

describe('OperationsSection', () => {
  it('lists the fixed dataset registry', () => {
    render(<OperationsSection />);
    expect(
      screen.getByRole('heading', { name: 'OpenNeuro datasets in use' })
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /ds000001/ })).toHaveAttribute(
      'href',
      'https://openneuro.org/datasets/ds000001'
    );
    expect(screen.getByText('MyConnectome')).toBeInTheDocument();
    expect(screen.getByText(/960 fixed datasets/)).toBeInTheDocument();
    expect(screen.getByText(/44,002 participants/)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: 'Inspect the full list' })
    ).toHaveAttribute(
      'href',
      'https://github.com/hieudoanm/stroke.fm/blob/master/packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml'
    );
    expect(
      screen.queryByText(/All public OpenNeuro MRI datasets/)
    ).not.toBeInTheDocument();
  });

  it('shows a flat shield badge for every workflow', () => {
    render(<OperationsSection />);
    const labels = [
      '01 catalog',
      '02 production',
      '03 fMRIPrep',
      '04 preprocess',
      '05 train',
      '06 validate',
    ];
    for (const label of labels) {
      const image = screen.getByRole('img', {
        name: `${label} workflow status`,
      });
      expect(image).toHaveAttribute(
        'src',
        expect.stringContaining('style=flat')
      );
      expect(image).toHaveAttribute(
        'src',
        expect.stringContaining('branch=master')
      );
    }
    expect(screen.getAllByRole('img')).toHaveLength(labels.length);
  });
});
