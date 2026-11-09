import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { TEAM_IDS, TEAM_NAMES, type MockPlayer } from './mock-scene';
import {
  groupVisibility,
  setGroupVisible,
  swapTeamColors,
  togglePlayer,
  type DisplayOptions,
  type GroupVisibility,
  type TeamColors,
} from './display-options';

interface DisplayPanelProps {
  readonly players: readonly MockPlayer[];
  readonly hiddenPlayerIds: ReadonlySet<string>;
  readonly onHiddenPlayerIdsChange: (next: ReadonlySet<string>) => void;
  readonly options: DisplayOptions;
  readonly onOptionsChange: (patch: Partial<DisplayOptions>) => void;
  readonly teamColors: TeamColors;
  readonly onTeamColorsChange: (next: TeamColors) => void;
}

/** Checkbox for a group of players; shows a mixed state when only some are visible. */
function GroupCheckbox({
  label,
  state,
  onChange,
}: {
  readonly label: ReactNode;
  readonly state: GroupVisibility;
  readonly onChange: (visible: boolean) => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.indeterminate = state === 'some';
  }, [state]);
  return (
    <label className="display-panel__row">
      <input
        ref={ref}
        type="checkbox"
        checked={state === 'all'}
        onChange={(event) => onChange(event.target.checked)}
      />
      {label}
    </label>
  );
}

function Toggle({
  label,
  checked,
  disabled = false,
  onChange,
}: {
  readonly label: string;
  readonly checked: boolean;
  readonly disabled?: boolean;
  readonly onChange: (checked: boolean) => void;
}) {
  const className = disabled
    ? 'display-panel__row display-panel__row--disabled'
    : 'display-panel__row';
  return (
    <label className={className}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      {label}
    </label>
  );
}

export function DisplayPanel({
  players,
  hiddenPlayerIds,
  onHiddenPlayerIdsChange,
  options,
  onOptionsChange,
  teamColors,
  onTeamColorsChange,
}: DisplayPanelProps) {
  const [expanded, setExpanded] = useState(true);
  const contentId = useId();
  const allIds = players.map((p) => p.id);
  const visibleCount = allIds.filter((id) => !hiddenPlayerIds.has(id)).length;

  const className = expanded ? 'display-panel' : 'display-panel display-panel--collapsed';

  return (
    <section className={className} aria-label="Display options">
      <div className="display-panel__header">
        <h2>Display</h2>
        <button
          type="button"
          className="display-panel__toggle"
          aria-expanded={expanded}
          aria-controls={contentId}
          aria-label={expanded ? 'Hide display options' : 'Show display options'}
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? 'Hide' : 'Show'}
        </button>
      </div>

      {/* Hidden rather than unmounted, so open player lists stay open. */}
      <div id={contentId} hidden={!expanded}>
        <fieldset>
          <legend>Players</legend>
          <GroupCheckbox
            label={`All players (${visibleCount}/${allIds.length})`}
            state={groupVisibility(allIds, hiddenPlayerIds)}
            onChange={(visible) =>
              onHiddenPlayerIdsChange(setGroupVisible(allIds, hiddenPlayerIds, visible))
            }
          />
          {TEAM_IDS.map((team) => {
            const teamPlayers = players.filter((p) => p.team === team);
            const ids = teamPlayers.map((p) => p.id);
            const shown = ids.filter((id) => !hiddenPlayerIds.has(id)).length;
            return (
              <div key={team} className="display-panel__team">
                <GroupCheckbox
                  label={
                    <>
                      <span
                        className="display-panel__swatch"
                        style={{ background: teamColors[team] }}
                        aria-hidden="true"
                      />
                      {TEAM_NAMES[team]} ({shown}/{ids.length})
                    </>
                  }
                  state={groupVisibility(ids, hiddenPlayerIds)}
                  onChange={(visible) =>
                    onHiddenPlayerIdsChange(setGroupVisible(ids, hiddenPlayerIds, visible))
                  }
                />
                <details>
                  <summary>Individual players</summary>
                  <ul className="display-panel__players">
                    {teamPlayers.map((p) => (
                      <li key={p.id}>
                        <label className="display-panel__row">
                          <input
                            type="checkbox"
                            checked={!hiddenPlayerIds.has(p.id)}
                            onChange={() =>
                              onHiddenPlayerIdsChange(togglePlayer(p.id, hiddenPlayerIds))
                            }
                          />
                          {p.label}
                          <span className="display-panel__role">{p.role}</span>
                        </label>
                      </li>
                    ))}
                  </ul>
                </details>
              </div>
            );
          })}
        </fieldset>

        <fieldset>
          <legend>Labels</legend>
          <Toggle
            label="Player IDs"
            checked={options.showPlayerIds}
            onChange={(v) => onOptionsChange({ showPlayerIds: v })}
          />
          <Toggle
            label="XYZ coordinates"
            checked={options.showCoordinates}
            onChange={(v) => onOptionsChange({ showCoordinates: v })}
          />
        </fieldset>

        <fieldset>
          <legend>Scene</legend>
          <Toggle
            label="Ball"
            checked={options.showBall}
            onChange={(v) => onOptionsChange({ showBall: v })}
          />
          <Toggle
            label="Pitch markings"
            checked={options.showMarkings}
            onChange={(v) => onOptionsChange({ showMarkings: v })}
          />
          <Toggle
            label="Goals"
            checked={options.showGoals}
            onChange={(v) => onOptionsChange({ showGoals: v })}
          />
          <Toggle
            label="Offside plane"
            checked={options.showOffsidePlane}
            onChange={(v) => onOptionsChange({ showOffsidePlane: v })}
          />
          <Toggle
            label="Offside ground marker"
            checked={options.showOffsideMarker}
            disabled={!options.showOffsidePlane}
            onChange={(v) => onOptionsChange({ showOffsideMarker: v })}
          />
        </fieldset>

        <fieldset>
          <legend>Team colours</legend>
          {TEAM_IDS.map((team) => (
            <label key={team} className="display-panel__row">
              <input
                type="color"
                value={teamColors[team]}
                onChange={(event) =>
                  onTeamColorsChange({ ...teamColors, [team]: event.target.value })
                }
              />
              {TEAM_NAMES[team]}
            </label>
          ))}
          <button type="button" onClick={() => onTeamColorsChange(swapTeamColors(teamColors))}>
            Swap colours
          </button>
        </fieldset>
      </div>
    </section>
  );
}
