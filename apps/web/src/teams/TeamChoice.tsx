import { TEAM_COLOUR, teamLetter, type TeamId, type TeamKit, type TeamMember } from './teams-api';
import './teams.css';

interface TeamChoiceProps {
  /** The person's current team classification, if they have one. */
  readonly member: TeamMember | null;
  readonly kits: readonly TeamKit[];
  readonly busy: boolean;
  readonly onChoose: (team: TeamId | null) => void;
  readonly onReset: () => void;
  /** Accessible name of the group, e.g. "Team of det_004". */
  readonly label: string;
}

function kitOf(kits: readonly TeamKit[], team: TeamId): TeamKit | undefined {
  return kits.find((k) => k.team === team);
}

/** One click puts a person in team A, team B or neither; a hand-set team can go back to automatic. */
export function TeamChoice({ member, kits, busy, onChoose, onReset, label }: TeamChoiceProps) {
  const corrected = member?.source === 'corrected';
  const current = member?.team ?? null;
  return (
    <div className="team-choice">
      <div className="team-choice__options" role="group" aria-label={label}>
        {([0, 1] as const).map((team) => {
          const kit = kitOf(kits, team);
          return (
            <button
              key={team}
              type="button"
              disabled={busy}
              aria-pressed={current === team}
              onClick={() => onChoose(team)}
            >
              <span className="team-chip" style={{ borderColor: TEAM_COLOUR[team], background: kit?.colour ?? 'transparent' }} />
              Team {teamLetter(team)}
            </button>
          );
        })}
        <button type="button" disabled={busy} aria-pressed={member !== null && current === null} onClick={() => onChoose(null)}>
          Neither
        </button>
      </div>
      {corrected ? (
        <p className="team-choice__note">
          Set by you (automatic: {member?.automatic_team === null || member?.automatic_team === undefined
            ? 'no team'
            : `Team ${teamLetter(member.automatic_team)}`}
          ).{' '}
          <button type="button" className="team-choice__reset" disabled={busy} onClick={onReset}>
            Back to automatic
          </button>
        </p>
      ) : member?.uncertain ? (
        <p className="team-choice__note">A close call between the two kits; worth checking.</p>
      ) : null}
    </div>
  );
}
