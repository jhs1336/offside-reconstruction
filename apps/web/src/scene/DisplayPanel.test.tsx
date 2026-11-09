import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { DisplayPanel } from './DisplayPanel';
import { buildMockPlayers } from './mock-scene';
import { DEFAULT_PITCH } from './pitch-dimensions';
import { DEFAULT_DISPLAY_OPTIONS, DEFAULT_TEAM_COLORS } from './display-options';

const noop = () => {};

function renderPanel() {
  return render(
    <DisplayPanel
      players={buildMockPlayers(DEFAULT_PITCH)}
      hiddenPlayerIds={new Set()}
      onHiddenPlayerIdsChange={noop}
      options={DEFAULT_DISPLAY_OPTIONS}
      onOptionsChange={noop}
      teamColors={DEFAULT_TEAM_COLORS}
      onTeamColorsChange={noop}
    />,
  );
}

describe('DisplayPanel collapse toggle', () => {
  it('starts expanded with its options visible', () => {
    renderPanel();
    const toggle = screen.getByRole('button', { name: 'Hide display options' });
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByLabelText('Ball')).toBeVisible();
  });

  it('collapses to the header and expands again', () => {
    renderPanel();

    fireEvent.click(screen.getByRole('button', { name: 'Hide display options' }));
    const showButton = screen.getByRole('button', { name: 'Show display options' });
    expect(showButton).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByLabelText('Ball')).not.toBeVisible();
    expect(screen.getByRole('heading', { name: 'Display' })).toBeVisible();

    fireEvent.click(showButton);
    expect(screen.getByRole('button', { name: 'Hide display options' })).toHaveAttribute(
      'aria-expanded',
      'true',
    );
    expect(screen.getByLabelText('Ball')).toBeVisible();
  });

  it('points the toggle at the content it controls', () => {
    renderPanel();
    const toggle = screen.getByRole('button', { name: 'Hide display options' });
    const contentId = toggle.getAttribute('aria-controls');
    expect(contentId).toBeTruthy();
    expect(document.getElementById(contentId!)).toContainElement(screen.getByLabelText('Ball'));
  });
});
