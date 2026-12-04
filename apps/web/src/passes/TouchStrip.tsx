import type { TouchRecord } from './pass-scan-api';

interface TouchStripProps {
  readonly count: number;
  readonly first: number;
  readonly last: number;
  readonly touches: readonly TouchRecord[];
  readonly current: number;
  readonly chosenId: string | null;
  readonly onPick: (touch: TouchRecord) => void;
}

/**
 * The scan's touches along the whole video: the scanned stretch shaded,
 * a tick per touch (taller for passes, faint when less likely), and the
 * frame on screen.
 */
export function TouchStrip({ count, first, last, touches, current, chosenId, onPick }: TouchStripProps) {
  const span = Math.max(count - 1, 1);
  const x = (frame: number) => (frame / span) * 1000;
  return (
    <svg className="touch-strip" viewBox="0 0 1000 18" preserveAspectRatio="none" role="img" aria-label="Touches found">
      <rect x={0} y={0} width={1000} height={18} className="touch-strip__bg" />
      <rect x={x(first)} y={0} width={Math.max(x(last) - x(first), 1)} height={18} className="touch-strip__scanned" />
      {touches.map((t) => (
        <rect
          key={t.id}
          data-testid="touch-tick"
          x={x(t.frame_index) - 1.5}
          y={t.kind === 'pass' ? 1 : 7}
          width={3}
          height={t.kind === 'pass' ? 16 : 10}
          className={`touch-strip__tick${t.shown ? '' : ' touch-strip__tick--low'}${t.id === chosenId ? ' touch-strip__tick--chosen' : ''}`}
          onClick={() => onPick(t)}
        >
          <title>{`${t.kind} at frame ${t.frame_index} (${Math.round(t.confidence * 100)}%)`}</title>
        </rect>
      ))}
      <rect x={x(current) - 0.75} y={0} width={1.5} height={18} className="touch-strip__now" />
    </svg>
  );
}
