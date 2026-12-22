const PATHS = {
  stacked: 'M2 2.500h12v4.500H2zM2 9h12v4.500H2z',
  side: 'M2 2.500h5v11H2zM9 2.500h5v11H9z',
  window: 'M2 2.500h12v11H2zM8 8.500h6M8 8.500v5',
  swap: 'M3 5.500h9M9.500 3l2.500 2.500L9.500 8M13 10.500H4M6.500 8 4 10.500 6.500 13',
  popout: 'M7 3H2.500v10.500H13V9M9.500 2.500h4v4M13.500 2.500 7.500 8.500',
  dock: 'M2 2.500h12v11H2zM2 8h12',
  close: 'M4 4l8 8M12 4l-8 8',
  check: 'M3 8.500 6.500 12 13 4.500',
  lock: 'M4 7.500h8v6H4zM5.500 7.500V5a2.500 2.500 0 0 1 5 0v2.500',
  redo: 'M13 8a5 5 0 1 1-1.600-3.700M13 2v3.200H9.800',
  left: 'M10 3 5 8l5 5',
  right: 'M6 3l5 5-5 5',
  expand: 'M2.500 6V2.500H6M10 2.500h3.500V6M13.500 10v3.500H10M6 13.500H2.500V10',
} as const;
export type IconName = keyof typeof PATHS;

export const Icon = ({ name, size = 16 }: { readonly name: IconName; readonly size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={PATHS[name]} />
  </svg>
);
