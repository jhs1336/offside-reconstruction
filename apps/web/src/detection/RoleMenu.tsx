import { useEffect, useRef, type ReactNode } from 'react';
import type { Detection, PersonRole } from './detection-api';
import { CLASS_COLOUR, CLASS_LABEL, ROLE_OPTIONS } from './detection';

interface RoleMenuProps {
  readonly detection: Detection;
  /** Where the click was, in pixels from the top-left of the frame area. */
  readonly x: number;
  readonly y: number;
  /** Size of the frame area, to keep the menu inside it. */
  readonly areaWidth: number;
  readonly areaHeight: number;
  /** Whether the person is drawn at the current threshold. */
  readonly shown: boolean;
  readonly busy: boolean;
  readonly onChoose: (role: PersonRole) => void;
  readonly onReset: () => void;
  readonly onClose: () => void;
  /** More choices under the roles, e.g. the person's team. */
  readonly extra?: ReactNode;
}

const MENU_WIDTH = 210;
const MENU_HEIGHT = 200;
const EXTRA_HEIGHT = 110;

/** The menu that opens on a clicked person: one click picks their role. */
export function RoleMenu({
  detection,
  x,
  y,
  areaWidth,
  areaHeight,
  shown,
  busy,
  onChoose,
  onReset,
  onClose,
  extra,
}: RoleMenuProps) {
  const first = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    first.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [detection.id, onClose]);

  const left = Math.max(0, Math.min(x + 10, Math.max(0, areaWidth - MENU_WIDTH)));
  const height = MENU_HEIGHT + (extra ? EXTRA_HEIGHT : 0);
  const top = Math.max(0, Math.min(y + 10, Math.max(0, areaHeight - height)));
  const corrected = detection.source === 'corrected';
  return (
    <div
      className="role-menu"
      role="dialog"
      aria-label={`Role of ${detection.id}`}
      style={{ left, top, width: MENU_WIDTH }}
      onPointerDown={(e) => e.stopPropagation()}
      onPointerUp={(e) => e.stopPropagation()}
    >
      <div className="role-menu__head">
        <span>
          <span className="detection__swatch" style={{ background: CLASS_COLOUR[detection.class_name] }} />
          {CLASS_LABEL[detection.class_name]} {detection.confidence.toFixed(2)}
        </span>
        <button type="button" className="role-menu__close" aria-label="Close" onClick={onClose}>
          ×
        </button>
      </div>
      {corrected && detection.automatic_class ? (
        <p className="role-menu__note">Set by you (was {CLASS_LABEL[detection.automatic_class]})</p>
      ) : !shown ? (
        <p className="role-menu__note">Found with a low score; choose a role to show it.</p>
      ) : null}
      <div className="role-menu__options" role="group" aria-label="This person is a">
        {ROLE_OPTIONS.map((option, i) => (
          <button
            key={option.role}
            ref={i === 0 ? first : undefined}
            type="button"
            disabled={busy}
            aria-pressed={detection.class_name === option.role}
            onClick={() => onChoose(option.role)}
          >
            <span className="detection__swatch" style={{ background: CLASS_COLOUR[option.role] }} />
            {option.label}
          </button>
        ))}
      </div>
      {corrected ? (
        <button type="button" className="role-menu__reset" disabled={busy} onClick={onReset}>
          Back to automatic
        </button>
      ) : null}
      {extra}
    </div>
  );
}
