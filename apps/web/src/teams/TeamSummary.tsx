import type { ReactNode } from 'react';
import { TEAM_COLOUR, teamLetter, type TeamClassification } from './teams-api';
import './teams.css';

interface TeamSummaryProps {
  readonly result: TeamClassification;
  /** What a member is called, e.g. "player" or "track". */
  readonly noun?: string;
  readonly children?: ReactNode;
}

/** The two kits found, how many are in each, and what needs checking. */
export function TeamSummary({ result, noun = 'player', children }: TeamSummaryProps) {
  const uncertain = result.members.filter((m) => m.uncertain).length;
  const corrected = result.members.filter((m) => m.source === 'corrected').length;
  return (
    <div className="team-summary">
      {result.teams.length > 0 ? (
        <ul className="team-summary__kits" aria-label="Teams">
          {result.teams.map((k) => (
            <li key={k.team}>
              <span
                className="team-chip"
                style={{ borderColor: TEAM_COLOUR[k.team], background: k.colour ?? 'transparent' }}
                title={k.colour ? `Kit colour ${k.colour}` : undefined}
              />
              Team {teamLetter(k.team)}: <strong>{k.members}</strong>
            </li>
          ))}
        </ul>
      ) : null}
      <p className="frame-panel__note" role="note" aria-label="Team classification">
        Two kits found by clustering clothing colours (shirt and shorts, grass left out).
        {uncertain ? ` ${uncertain} ${noun}${uncertain === 1 ? ' is a close call' : 's are close calls'} (marked ?).` : ''}
        {corrected ? ` ${corrected} set by you.` : ''}
        {result.separation !== null ? ` Kits ${(100 * result.separation).toFixed(0)}% apart.` : ''}
      </p>
      {result.warnings.map((w) => (
        <p key={w} className="detection__warning" role="note">
          {w}
        </p>
      ))}
      {children}
    </div>
  );
}
