import { useState } from 'react';
import { CLASS_LABEL } from '../detection/detection';
import { TeamChoice } from '../teams/TeamChoice';
import { TEAM_COLOUR, teamLetter, type TeamId, type TeamKit } from '../teams/teams-api';
import {
  resetAttackDirection,
  resetAttackTeam,
  resetBall,
  resetBallHeight,
  resetOffsideRole,
  resetPlacement,
  removePerson,
  setAttackDirection,
  setAttackTeam,
  setBall,
  setOffsideRole,
  setPersonTeam,
  type AttackChoice,
  type OffsideRole,
  type OffsideSelection,
  type SceneBall,
  type ScenePerson,
  type SelectionMember,
} from './selection-api';
import type { BallHypothesis } from '../world/world-api';
import {
  BALL_KEY,
  ballHeightText,
  byRole,
  DIRECTION_LABEL,
  formatDepth,
  formatPitchPoint,
  metres,
  METHOD_TEXT,
  personColour,
  ROLE_COLOUR,
  ROLE_LABEL,
  ROLE_ORDER,
  ROLE_PLURAL,
  ROLE_TAG,
  teamMemberOf,
  teamName,
} from './selection';
import type { SelectionState } from './use-selection';

/**
 * A placement tool: where the next click on the frame goes (`under`: the pitch
 * point under the ball; `mark`: a body part's most forward point; `boundary`:
 * a pitch point the offside boundary goes through).
 */
export type Tool = 'select' | 'ball' | 'add' | 'place' | 'under' | 'mark' | 'boundary';

function Corrected({ show }: { readonly show: boolean }) {
  return show ? (
    <span className="selection__corrected" title="Set by you">
      ✎
    </span>
  ) : null;
}

export function AttackSection({
  incidentId,
  attack,
  kits,
  state,
}: {
  readonly incidentId: string;
  readonly attack: AttackChoice;
  readonly kits: readonly TeamKit[];
  readonly state: SelectionState;
}) {
  const kit = (team: TeamId) => kits.find((k) => k.team === team);
  return (
    <section className="selection__section" aria-label="Attack">
      <h3>Attack</h3>
      <div className="selection__choice" role="group" aria-label="Attacking team">
        <span className="selection__choice-label">Attacking team</span>
        {([0, 1] as const).map((team) => (
          <button
            key={team}
            type="button"
            disabled={state.busy}
            aria-pressed={attack.team === team}
            onClick={() => void state.change(() => setAttackTeam(incidentId, team))}
          >
            <span className="team-chip" style={{ borderColor: TEAM_COLOUR[team], background: kit(team)?.colour ?? 'transparent' }} />
            Team {teamLetter(team)}
          </button>
        ))}
        <Corrected show={attack.team_source === 'corrected'} />
      </div>
      <Reason
        corrected={attack.team_source === 'corrected'}
        automatic={attack.automatic_team === null ? 'none' : teamName(attack.automatic_team)}
        reason={attack.team_reason}
        busy={state.busy}
        onReset={() => void state.change(() => resetAttackTeam(incidentId))}
      />
      <div className="selection__choice" role="group" aria-label="Direction of attack">
        <span className="selection__choice-label">Attacking</span>
        {(['left', 'right'] as const).map((d) => (
          <button
            key={d}
            type="button"
            disabled={state.busy}
            aria-pressed={attack.direction === d}
            onClick={() => void state.change(() => setAttackDirection(incidentId, d))}
          >
            {DIRECTION_LABEL[d]}
          </button>
        ))}
        <Corrected show={attack.direction_source === 'corrected'} />
      </div>
      <Reason
        corrected={attack.direction_source === 'corrected'}
        automatic={attack.automatic_direction === null ? 'none' : `the ${attack.automatic_direction} goal`}
        reason={attack.direction_reason}
        busy={state.busy}
        onReset={() => void state.change(() => resetAttackDirection(incidentId))}
      />
    </section>
  );
}

function Reason({
  corrected,
  automatic,
  reason,
  busy,
  onReset,
}: {
  readonly corrected: boolean;
  readonly automatic: string;
  readonly reason: string | null;
  readonly busy: boolean;
  readonly onReset: () => void;
}) {
  if (corrected) {
    return (
      <p className="selection__note">
        Set by you (system: {automatic}
        {reason ? `, as ${reason}` : ''}).{' '}
        <button type="button" className="selection__link" disabled={busy} onClick={onReset}>
          Back to automatic
        </button>
      </p>
    );
  }
  return reason ? <p className="selection__note">Suggested: {reason}.</p> : null;
}

export function RoleLists({
  selection,
  selectedKey,
  onSelect,
}: {
  readonly selection: OffsideSelection;
  readonly selectedKey: string | null;
  readonly onSelect: (key: string) => void;
}) {
  const groups = byRole(selection);
  const people = new Map(selection.people.map((p) => [p.key, p]));
  const ball = selection.ball;
  return (
    <section className="selection__section" aria-label="Selected">
      <h3>Selected</h3>
      {ROLE_ORDER.map((role) => (
        <div key={role} className="selection__group">
          <h4>
            <span className="selection__role-swatch" style={{ background: ROLE_COLOUR[role] }} />
            {ROLE_PLURAL[role]} ({groups[role].length})
          </h4>
          {groups[role].length === 0 ? (
            <p className="selection__note">None.</p>
          ) : (
            <ul className="selection__list" aria-label={ROLE_PLURAL[role]}>
              {groups[role].map((m) => {
                const p = people.get(m.key);
                return (
                  <li key={m.key}>
                    <button
                      type="button"
                      className="selection__item"
                      aria-pressed={selectedKey === m.key}
                      onClick={() => onSelect(m.key)}
                      title={m.reason ?? undefined}
                    >
                      <span className="selection__team-dot" style={{ background: p ? personColour(p) : undefined }} />
                      <span>{m.key}</span>
                      <span className="selection__item-meta">
                        {p ? teamLetter(p.team) : ''} {formatDepth(m.depth_m)}
                      </span>
                      <Corrected show={m.source === 'corrected'} />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      ))}
      <div className="selection__group">
        <h4>
          <span className="selection__role-swatch selection__role-swatch--ball" />
          Ball
        </h4>
        {ball === null ? (
          <p className="selection__note">Not found: put it on the frame.</p>
        ) : (
          <button
            type="button"
            className="selection__item"
            aria-pressed={selectedKey === BALL_KEY}
            onClick={() => onSelect(BALL_KEY)}
          >
            <span>{ball.origin === 'detection' ? `Detected (${ball.detection_id})` : ball.origin === 'track' ? 'From the ball track' : ball.origin === 'scan' ? 'From the video search' : 'Put by you'}</span>
            <span className="selection__item-meta">
              {formatPitchPoint(ball.pitch_m)}, {ball.height_m.toFixed(2)} m up
              {ball.reconstruction?.state === 'airborne' ? ' · in the air' : ''}
            </span>
            <Corrected show={ball.source === 'corrected'} />
          </button>
        )}
      </div>
    </section>
  );
}

const ROLE_CHOICES: readonly (OffsideRole | null)[] = ['passer', 'attacker', 'defender', null];
const ELIGIBLE = new Set(['player', 'goalkeeper', 'person']);

export function PersonInspector({
  incidentId,
  person,
  member,
  kits,
  state,
  tool,
  onTool,
  onRemoved,
}: {
  readonly incidentId: string;
  readonly person: ScenePerson;
  readonly member: SelectionMember | null;
  readonly kits: readonly TeamKit[];
  readonly state: SelectionState;
  readonly tool: Tool;
  readonly onTool: (tool: Tool) => void;
  readonly onRemoved: () => void;
}) {
  const eligible = ELIGIBLE.has(person.class_name);
  const manual = person.origin === 'manual';
  const role = member?.role ?? null;
  return (
    <section className="selection__section selection__inspector" aria-label={`Selected person ${person.key}`}>
      <h3>
        <span className="selection__team-dot" style={{ background: personColour(person) }} />
        {person.key}{' '}
        <span className="selection__item-meta">
          {manual ? 'added by you' : `${CLASS_LABEL[person.class_name]} ${person.score?.toFixed(2) ?? ''}`}
        </span>
      </h3>
      {eligible ? (
        <>
          <div className="selection__choice" role="group" aria-label={`Role of ${person.key}`}>
            {ROLE_CHOICES.map((r) => (
              <button
                key={r ?? 'none'}
                type="button"
                disabled={state.busy}
                aria-pressed={role === r}
                title={r === null ? 'Not selected (N)' : `${ROLE_LABEL[r]} (${r[0].toUpperCase()})`}
                onClick={() => void state.change(() => setOffsideRole(incidentId, person.key, r))}
              >
                {r !== null ? <span className="selection__role-swatch" style={{ background: ROLE_COLOUR[r] }} /> : null}
                {r === null ? 'None' : ROLE_LABEL[r]}
              </button>
            ))}
          </div>
          {member?.source === 'corrected' ? (
            <p className="selection__note">
              Set by you (system: {member.automatic_role ? ROLE_LABEL[member.automatic_role] : 'none'}
              {member.reason ? `, ${member.reason}` : ''}).{' '}
              <button
                type="button"
                className="selection__link"
                disabled={state.busy}
                onClick={() => void state.change(() => resetOffsideRole(incidentId, person.key))}
              >
                Back to automatic
              </button>
            </p>
          ) : member?.reason ? (
            <p className="selection__note">
              {role ? `Suggested ${ROLE_TAG[role]}` : 'Not suggested'}: {member.reason}.
            </p>
          ) : null}
        </>
      ) : (
        <p className="selection__note">
          A {CLASS_LABEL[person.class_name].toLowerCase()} takes no offside role. If this is a player, change the
          role in Player detection.
        </p>
      )}
      <p className="selection__choice-label">Team</p>
      <TeamChoice
        member={teamMemberOf(person)}
        kits={kits}
        busy={state.busy}
        label={`Team of ${person.key}`}
        onChoose={(team) =>
          void (manual ? state.change(() => setPersonTeam(incidentId, person.key, team)) : state.setTeam(person.key, team))
        }
        onReset={() => void state.resetTeam(person.key)}
      />
      <p className="selection__choice-label">Stands at</p>
      <p className="selection__note">
        {formatPitchPoint(person.pitch_m)}
        {person.uncertainty_m !== null ? ` ±${person.uncertainty_m.toFixed(2)}` : ''}, {METHOD_TEXT[person.method]}
        {member?.depth_m != null ? `; ${formatDepth(member.depth_m)}` : ''}.
      </p>
      <div className="selection__actions">
        <button type="button" aria-pressed={tool === 'place'} disabled={state.busy} onClick={() => onTool(tool === 'place' ? 'select' : 'place')}>
          {tool === 'place' ? 'Click their feet on the frame… (Esc)' : 'Click where they stand'}
        </button>
        {!manual && person.placement_source === 'corrected' ? (
          <button
            type="button"
            disabled={state.busy}
            onClick={() => void state.change(() => resetPlacement(incidentId, person.key))}
          >
            Back to automatic position
          </button>
        ) : null}
        {manual ? (
          <button
            type="button"
            disabled={state.busy}
            onClick={() => void state.change(() => removePerson(incidentId, person.key)).then((ok) => ok && onRemoved())}
          >
            Remove this person
          </button>
        ) : null}
      </div>
    </section>
  );
}

const HYPOTHESIS_LABEL: Record<BallHypothesis['kind'], string> = {
  ground_plane: 'On the pitch',
  size: 'Its apparent size',
  contact: 'On the player it touches',
  rolling: 'Its path, rolling',
  ballistic: 'Its path, in flight',
};

/** The tallest height the slider offers (m); the number input goes to 40. */
const SLIDER_MAX_M = 10;

/** Remount (key it by the ball's height) to show a new height in the input. */
export function BallInspector({
  incidentId,
  ball,
  automatic,
  state,
  tool,
  onTool,
}: {
  readonly incidentId: string;
  readonly ball: SceneBall;
  readonly automatic: SceneBall | null;
  readonly state: SelectionState;
  readonly tool: Tool;
  readonly onTool: (tool: Tool) => void;
}) {
  const [height, setHeight] = useState(ball.height_m.toFixed(2));
  const value = Number(height);
  const valid = height.trim() !== '' && Number.isFinite(value) && value >= 0 && value <= 40;
  const r = ball.reconstruction ?? null;
  const manual = r !== null && (r.method === 'manual' || r.method === 'manual_point_under');
  const apply = (h: number) => void state.change(() => setBall(incidentId, { height_m: Number(h.toFixed(3)) }));
  return (
    <section className="selection__section selection__inspector" aria-label="Selected ball">
      <h3>
        <span className="selection__role-swatch selection__role-swatch--ball" />
        Ball{' '}
        <span className="selection__item-meta">
          {ball.origin === 'detection'
            ? `detected, ${ball.detection_id} ${ball.score?.toFixed(2) ?? ''}`
            : ball.origin === 'track'
              ? 'from the ball track (the player detection missed it)'
              : ball.origin === 'scan'
                ? 'from the video search (the ball track missed it)'
                : 'put by you'}
        </span>
      </h3>
      {r !== null ? <p className="selection__ball-state" data-state={r.state}>{ballHeightText(r)}</p> : null}
      <p className="selection__note">
        Over {formatPitchPoint(ball.pitch_m)}; centre {ball.height_m.toFixed(2)} m above the pitch, on its ray
        from the camera. {r === null ? 'The calibration has no full camera: its height cannot be read, only set.' : null}
        {manual && r !== null ? ` The system reads ${metres(r.automatic_height_m, r.automatic_sigma_m)}.` : null}
      </p>
      {r !== null && r.hypotheses.length > 0 ? (
        <ul className="selection__readings" aria-label="Readings of the ball's height">
          {r.hypotheses.map((h) => (
            <li key={h.kind} title={h.detail}>
              <span>{HYPOTHESIS_LABEL[h.kind]}</span>
              <span className="selection__item-meta">
                {h.height_m === null ? 'none' : metres(h.height_m, h.sigma_m)}
              </span>
              {h.height_m !== null ? (
                <button
                  type="button"
                  disabled={state.busy || Math.abs(h.height_m - ball.height_m) < 0.005}
                  onClick={() => apply(h.height_m as number)}
                >
                  Use
                </button>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
      <form
        className="selection__height"
        onSubmit={(e) => {
          e.preventDefault();
          if (valid) apply(value);
        }}
      >
        <label>
          Height (m){' '}
          <input
            type="range"
            min={0}
            max={SLIDER_MAX_M}
            step={0.05}
            value={Math.min(valid ? value : 0, SLIDER_MAX_M)}
            aria-label="Ball height slider"
            onChange={(e) => setHeight(e.target.value)}
          />
          <input
            type="number"
            min={0}
            max={40}
            step={0.05}
            value={height}
            aria-label="Ball height in metres"
            onChange={(e) => setHeight(e.target.value)}
          />
        </label>
        <button type="submit" disabled={state.busy || !valid || value === ball.height_m}>
          Set height
        </button>
      </form>
      <div className="selection__actions">
        <button type="button" aria-pressed={tool === 'ball'} disabled={state.busy} onClick={() => onTool(tool === 'ball' ? 'select' : 'ball')}>
          {tool === 'ball' ? 'Click the ball on the frame… (Esc)' : 'Click where the ball is'}
        </button>
        {r !== null ? (
          <button type="button" aria-pressed={tool === 'under'} disabled={state.busy} onClick={() => onTool(tool === 'under' ? 'select' : 'under')}>
            {tool === 'under' ? 'Click the pitch under the ball… (Esc)' : 'Click the pitch under the ball'}
          </button>
        ) : null}
        {manual ? (
          <button type="button" disabled={state.busy} onClick={() => void state.change(() => resetBallHeight(incidentId))}>
            Back to the system’s height
          </button>
        ) : null}
        {ball.source === 'corrected' ? (
          <button type="button" disabled={state.busy} onClick={() => void state.change(() => resetBall(incidentId))}>
            {automatic ? 'Back to the detected ball' : 'Remove the ball'}
          </button>
        ) : null}
      </div>
      {r !== null && r.notes.length > 0 ? (
        <ul className="selection__ball-notes">
          {r.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
