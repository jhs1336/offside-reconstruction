import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { Boundary } from './Boundary';

afterEach(() => vi.restoreAllMocks());

it('keeps what breaks to itself, and draws it again when asked', () => {
  vi.spyOn(console, 'error').mockImplementation(() => undefined);
  let broken = true;
  const Picture = () => {
    if (broken) throw new Error('No graphics.');
    return <p>The 3D</p>;
  };
  const onError = vi.fn();
  render(
    <>
      <p>The footage</p>
      <Boundary onError={onError} instead={(error, again) => <button type="button" onClick={again}>{error.message}</button>}><Picture /></Boundary>
    </>,
  );
  expect(screen.getByText('The footage')).toBeInTheDocument();
  expect(onError).toHaveBeenCalledOnce();
  broken = false;
  fireEvent.click(screen.getByRole('button', { name: 'No graphics.' }));
  expect(screen.getByText('The 3D')).toBeInTheDocument();
});
