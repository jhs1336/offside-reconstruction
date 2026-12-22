import { StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { MockBar } from './MockBar';
import './base.css';

/** `ownRow`: the bar gets a strip of its own instead of lying over the page's top edge. */
export function mount(page: ReactNode, { ownRow = false } = {}) {
  document.body.classList.toggle('mock-own-row', ownRow);
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      {page}
      <MockBar />
    </StrictMode>,
  );
}
