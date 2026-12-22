/**
 * The footage and the 3D: one of them, both sharing the space, or one in a
 * window over the other that can be dragged, resized and swapped. Both stay
 * mounted, so changing the layout never reloads the 3D.
 */
import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { Icon, type IconName } from '../ui/Icon';

export type PictureId = 'footage' | '3d';
export interface Layout {
  readonly show: PictureId | 'both';
  /** How two pictures share the space: stacked, side by side, or one in a window over the other. */
  readonly arrange: 'stacked' | 'beside' | 'window';
  /** The large (or first) picture when both show. */
  readonly main: PictureId;
  /** The first picture's share when they share the space. */
  readonly split: number;
  /** The window: where it sits in the free space (0 to 1 each way) and its width in pixels. */
  readonly window: { readonly x: number; readonly y: number; readonly width: number };
}
export const FIRST_LAYOUT: Layout = { show: 'both', arrange: 'stacked', main: 'footage', split: 0.5, window: { x: 1, y: 1, width: 400 } };

const HEAD = 34;
const EDGE = 12;
const GAP = 7;
const SMALLEST = 240;
const clamp = (v: number, low: number, high: number) => Math.min(Math.max(v, low), Math.max(low, high));
const other = (p: PictureId): PictureId => (p === 'footage' ? '3d' : 'footage');
const NAME: Readonly<Record<PictureId, string>> = { footage: 'Footage', '3d': '3D' };

interface Box {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}
/** The window's box in a W × H area: its picture keeps the video's shape. */
function windowBox(w: Layout['window'], W: number, H: number): Box {
  const widest = Math.min(W - 2 * EDGE, ((H - 2 * EDGE - HEAD) * 16) / 9);
  const width = clamp(w.width, SMALLEST, widest);
  const height = (width * 9) / 16 + HEAD;
  return { width, height, left: EDGE + w.x * (W - 2 * EDGE - width), top: EDGE + w.y * (H - 2 * EDGE - height) };
}
/** Back to the stored form, sticking to an edge it is nearly touching. */
function windowAt(box: Pick<Box, 'left' | 'top' | 'width'>, W: number, H: number, snap: boolean): Layout['window'] {
  const height = (box.width * 9) / 16 + HEAD;
  const share = (at: number, room: number) => {
    if (room <= 0) return 0;
    const px = clamp(at - EDGE, 0, room);
    return snap && px < 26 ? 0 : snap && px > room - 26 ? 1 : px / room;
  };
  return { width: box.width, x: share(box.left, W - 2 * EDGE - box.width), y: share(box.top, H - 2 * EDGE - height) };
}

/** Follow the pointer from here until it lets go. */
function follow(e: PointerEvent<HTMLElement>, move: (dx: number, dy: number) => void, end?: (dx: number, dy: number) => void) {
  const el = e.currentTarget;
  const [x, y] = [e.clientX, e.clientY];
  e.preventDefault();
  el.setPointerCapture(e.pointerId);
  el.onpointermove = (p) => move(p.clientX - x, p.clientY - y);
  el.onpointerup = el.onpointercancel = (p) => {
    el.onpointermove = el.onpointerup = el.onpointercancel = null;
    end?.(p.clientX - x, p.clientY - y);
  };
}

const CORNERS = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]] as const;

export function Panes({ layout, onLayout, shown, footage, scene, bars, sceneTools }: {
  readonly layout: Layout;
  readonly onLayout: (part: Partial<Layout>) => void;
  /** What can be shown now: the 3D exists only once it is built. */
  readonly shown: Layout['show'];
  readonly footage: ReactNode;
  /** Null: not built. */
  readonly scene: ReactNode | null;
  /** Over the 3D while it has no title bar. */
  readonly bars?: ReactNode;
  /** In the 3D's title bar. */
  readonly sceneTools?: ReactNode;
}) {
  const area = useRef<HTMLDivElement>(null);
  const [[W, H], setSize] = useState([0, 0]);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setSize([entry.contentRect.width, entry.contentRect.height]));
    watch.observe(area.current!);
    return () => watch.disconnect();
  }, []);
  const { arrange, main, split } = layout;
  const both = shown === 'both';
  const small = both && arrange === 'window' ? other(main) : null;

  const boxOf = (p: PictureId): Box => {
    const full = { left: 0, top: 0, width: W, height: H };
    if (!both) return full;
    if (p === small) return windowBox(layout.window, W, H);
    if (arrange === 'window') return full;
    const first = p === main;
    const room = (arrange === 'stacked' ? H : W) - GAP;
    const a = Math.round(room * split);
    return arrange === 'stacked'
      ? { left: 0, width: W, top: first ? 0 : a + GAP, height: first ? a : room - a }
      : { top: 0, height: H, left: first ? 0 : a + GAP, width: first ? a : room - a };
  };

  const drag = (e: PointerEvent<HTMLElement>) => {
    if ((e.target as Element).closest('button, select, input')) return;
    const from = windowBox(layout.window, W, H);
    const to = (dx: number, dy: number, snap: boolean) =>
      onLayout({ window: windowAt({ left: from.left + dx, top: from.top + dy, width: from.width }, W, H, snap) });
    setBusy(true);
    follow(e, (dx, dy) => to(dx, dy, false), (dx, dy) => {
      setBusy(false);
      to(dx, dy, true);
    });
  };
  const resize = (e: PointerEvent<HTMLElement>, sx: number, sy: number) => {
    const from = windowBox(layout.window, W, H);
    const [right, bottom] = [from.left + from.width, from.top + from.height];
    // The opposite corner stays where it is, so it can only grow as far as the area does.
    const roomX = sx < 0 ? right - EDGE : W - EDGE - from.left;
    const roomY = ((sy < 0 ? bottom - EDGE : H - EDGE - from.top) - HEAD) * (16 / 9);
    setBusy(true);
    follow(
      e,
      (dx, dy) => {
        const grow = Math.abs(sx * dx) > Math.abs((sy * dy * 16) / 9) ? sx * dx : (sy * dy * 16) / 9;
        const width = clamp(from.width + grow, SMALLEST, Math.min(roomX, roomY));
        const height = (width * 9) / 16 + HEAD;
        onLayout({ window: windowAt({ width, left: sx < 0 ? right - width : from.left, top: sy < 0 ? bottom - height : from.top }, W, H, false) });
      },
      () => setBusy(false),
    );
  };
  const divide = (e: PointerEvent<HTMLElement>) => {
    const room = arrange === 'stacked' ? H : W;
    setBusy(true);
    follow(e, (dx, dy) => onLayout({ split: clamp(split + (arrange === 'stacked' ? dy : dx) / room, 0.2, 0.8) }), () => setBusy(false));
  };
  const divideKey = (e: KeyboardEvent) => {
    const by = { ArrowUp: -0.05, ArrowLeft: -0.05, ArrowDown: 0.05, ArrowRight: 0.05 }[e.key];
    if (by === undefined) return;
    e.preventDefault();
    e.stopPropagation();
    onLayout({ split: clamp(split + by, 0.2, 0.8) });
  };

  const button = (icon: IconName, label: string, act: () => void) => (
    <button type="button" className="icon" data-tip={label} aria-label={label} onClick={act}><Icon name={icon} /></button>
  );
  const pane = (p: PictureId, content: ReactNode, tools: ReactNode) => {
    const visible = both || shown === p;
    const inWindow = p === small;
    const headed = both && (inWindow || arrange !== 'window');
    return (
      <section key={p} className="pane" aria-label={NAME[p]} data-window={inWindow || undefined} data-hidden={!visible || undefined} style={boxOf(p) as CSSProperties}>
        {headed ? (
          <header onPointerDown={inWindow ? drag : undefined} onDoubleClick={inWindow ? () => onLayout({ main: p }) : undefined}>
            <strong>{NAME[p]}</strong>
            {tools}
            {button('swap', inWindow ? `Make the ${NAME[p]} the large picture` : 'Swap the two pictures', () => onLayout({ main: inWindow ? p : other(main) }))}
            {inWindow
              ? button('dock', 'Put it back beside the other picture', () => onLayout({ arrange: 'stacked' }))
              : button('popout', `Pop the ${NAME[p]} out into a window`, () => onLayout({ arrange: 'window', main: other(p) }))}
            {inWindow ? button('close', `Hide the ${NAME[p]}`, () => onLayout({ show: main })) : null}
          </header>
        ) : null}
        <div className="pane__picture">{content}</div>
        {p === '3d' && visible && !headed ? bars : null}
        {inWindow
          ? CORNERS.map(([sx, sy]) => (
              <i
                key={`${sx}${sy}`}
                className="grip"
                data-x={sx}
                data-y={sy}
                style={{ cursor: sx * sy > 0 ? 'nwse-resize' : sx * sy < 0 ? 'nesw-resize' : sx ? 'ew-resize' : 'ns-resize' }}
                onPointerDown={(e) => resize(e, sx, sy)}
              />
            ))
          : null}
      </section>
    );
  };
  return (
    <div className="panes" ref={area} data-busy={busy || undefined}>
      {W > 0 ? pane('footage', footage, null) : null}
      {W > 0 && scene !== null ? pane('3d', scene, sceneTools) : null}
      {both && arrange !== 'window' ? (
        <div
          className="divider"
          role="separator"
          tabIndex={0}
          aria-label="Share the space between the pictures"
          aria-orientation={arrange === 'stacked' ? 'horizontal' : 'vertical'}
          aria-valuenow={Math.round(split * 100)}
          style={
            arrange === 'stacked'
              ? { left: 0, right: 0, top: Math.round((H - GAP) * split), height: GAP, cursor: 'row-resize' }
              : { top: 0, bottom: 0, left: Math.round((W - GAP) * split), width: GAP, cursor: 'col-resize' }
          }
          onPointerDown={divide}
          onKeyDown={divideKey}
          onDoubleClick={() => onLayout({ split: 0.5 })}
        />
      ) : null}
    </div>
  );
}

/** Footage, Both, 3D; and with both, how they share the space. */
export function LayoutSwitch({ layout, onLayout, shown, ready }: {
  readonly layout: Layout;
  readonly onLayout: (part: Partial<Layout>) => void;
  readonly shown: Layout['show'];
  /** The 3D is built. */
  readonly ready: boolean;
}) {
  return (
    <div className="switch">
      <div role="group" aria-label="Pictures">
        {(['footage', 'both', '3d'] as const).map((s) => (
          <button key={s} type="button" aria-pressed={shown === s} disabled={s !== 'footage' && !ready} data-tip={s === 'footage' || ready ? undefined : 'The 3D is ready after the Bodies step'} onClick={() => onLayout({ show: s })}>
            {s === 'both' ? 'Both' : NAME[s]}
          </button>
        ))}
      </div>
      {shown === 'both' ? (
        <div role="group" aria-label="Arrangement">
          {([['stacked', 'One above the other'], ['beside', 'Side by side'], ['window', 'One in a window over the other']] as const).map(([a, label]) => (
            <button key={a} type="button" className="icon" data-tip={label} aria-label={label} aria-pressed={layout.arrange === a} onClick={() => onLayout({ arrange: a })}>
              <Icon name={a} />
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
