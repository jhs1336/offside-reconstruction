import { StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { MockBar } from './MockBar';
import './base.css';

/**
 * `ownRow`: the bar gets a strip of its own instead of lying over the page's top edge.
 * `long`: a page that scrolls, with a top bar of its own: ours goes to the bottom.
 */
export function mount(page: ReactNode, { ownRow = false, long = false } = {}) {
  document.body.classList.toggle('mock-own-row', ownRow);
  document.documentElement.classList.toggle('mock-long', long);
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      {page}
      <MockBar />
    </StrictMode>,
  );
}
