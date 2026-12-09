import { useState } from 'react';
import { FOOTBALL_STANDARDS, type FootballSettings, type FootballStandard } from './field-settings-api';
import type { FootballState } from './use-football';

interface FootballPanelProps {
  readonly state: FootballState;
}

/**
 * Soccer on an American or Canadian football field, for the whole video.
 * Off by default; on, the line tool offers the football field's lines (by
 * the numbers painted beside them), and automatic calibration is not used.
 */
export function FootballPanel({ state }: FootballPanelProps) {
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const football = state.football;

  const save = (next: FootballSettings | null) => {
    setSaving(true);
    setError(null);
    state.save(next).then(
      () => setSaving(false),
      (err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setSaving(false);
      },
    );
  };

  return (
    <section className="frame-panel football" aria-label="Football field">
      <h2>Football field</h2>
      <label className="line-colours__toggle">
        <input
          type="checkbox"
          checked={football !== null}
          disabled={!state.loaded || saving}
          onChange={(event) =>
            save(event.target.checked ? { standard: 'nfl' } : null)
          }
        />
        The soccer pitch is painted on an American or Canadian football field
      </label>
      <p className="frame-panel__note">
        For the whole video. The line tool then offers the football field&apos;s lines (yard lines by their painted
        numbers, sidelines, hash rows), and where the soccer pitch sits on the football field is measured from the
        lines you draw, never assumed. Automatic calibration is not offered: the network takes yard lines for soccer
        markings.
      </p>
      {football !== null ? (
        <>
          <label className="calibration__picker">
            Football field
            <select
              value={football.standard}
              disabled={saving}
              onChange={(event) => save({ ...football, standard: event.target.value as FootballStandard })}
            >
              {FOOTBALL_STANDARDS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
        </>
      ) : null}
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}
