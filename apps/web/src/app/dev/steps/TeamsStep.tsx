/** The Teams step, measured: how the kits were told apart, how close each call was, and why everyone has the part they have. */
import { useEffect, useRef } from 'react';
import { ROLE_KEYS, ROLE_LABEL } from '../../../selection/selection';
import { resetSelection, setOffsideRole } from '../../../selection/selection-api';
import { classifyFrameTeams, REASON_LABEL, teamLetter } from '../../../teams/teams-api';
import { isTyping } from '../../../video/keys';
import { Button, Facts, Section } from '../../ui/controls';
import { m, num, pct, when, words } from '../format';
import type { StepProps } from '../IncidentTools';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct } from '../use-read';

const Shirt = ({ colour }: { readonly colour: string | null }) => (colour === null ? <>–</> : <><i className="dev-swatch" style={{ background: colour }} /><code>{colour}</code></>);

/** P, A, D and N make whoever is picked the passer, an attacker, a defender or neither. */
function useRoleKeys(work: StepProps['work']): void {
  const latest = useRef(work);
  useEffect(() => {
    latest.current = work;
  });
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const { person, people, id } = latest.current;
      const to = ROLE_KEYS[e.key.toLowerCase()];
      if (to === undefined || person === null || people.busy || isTyping(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
      void people.change(() => setOffsideRole(id, person.key, to));
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, []);
}

export function TeamsStep({ work, reads: { saved, again } }: StepProps) {
  useRoleKeys(work);
  const { busy, error, act } = useAct();
  const t = saved.teams?.result ?? null;
  const { selection, people } = work;
  const a = selection?.attack ?? null;
  const person = (key: string) => work.byKey.get(key);
  return (
    <Columns>
      <Column>
        <Section title="The two kits">
          {t !== null ? (
            <Facts rows={[
              ...t.teams.map((k) => [`Team ${teamLetter(k.team)}, ${work.teamName(k.team)}`, <span key={k.team}><Shirt colour={k.colour} /> {k.members} people</span>] as const),
              ['How far apart', pct(t.separation)], ['Only one kit seen', t.one_kit ? 'yes' : 'no'], ['Told by', words(t.method.features)], ['Grouped by', words(t.method.clustering)], ['With a mask', t.method.masked], ['Took', `${num(t.elapsed_s)} s`], ['Made', when(t.created_at)],
            ]} />
          ) : <p className="note">Not told apart yet.</p>}
          <Notes of={t?.warnings} />
          <Problem text={error} />
          <div className="actions"><Button disabled={busy !== null || people.busy} onClick={() => void act('teams', async () => {
            await classifyFrameTeams(work.id);
            await people.reload();
          }).then(again.teams)}>Tell them apart again</Button></div>
        </Section>
        {a !== null ? (
          <Section title="Who attacks">
            <Facts rows={[
              ['Team', `${a.team === null ? 'not known' : work.teamName(a.team)}${a.team_source === 'corrected' ? `, set by hand (found: ${work.teamName(a.automatic_team)})` : ''}`],
              ['Towards', `${a.direction ?? 'not known'}${a.direction_source === 'corrected' ? `, set by hand (found: ${a.automatic_direction ?? 'none'})` : ''}`],
              ['Near the ball', (a.contested ?? []).map(work.nameOf).join(', ') || 'one team only'],
            ]} />
            <Notes of={[a.team_reason, a.direction_reason].filter((x): x is string => x !== null).map(work.say)} />
            {selection!.line ? <Facts rows={[['First guess at the line', `${m(selection!.line.depth_m)} from goal, by ${words(selection!.line.by)}`], ['Passer within', m(selection!.settings.passer_radius_m)], ['Margin allowed', m(selection!.settings.margin_m)], ['Keeper’s zone', m(selection!.settings.keeper_zone_m)]]} /> : null}
            <Notes of={selection!.warnings} />
            <div className="actions"><Button disabled={people.busy} onClick={() => { if (window.confirm('Drop every correction of people, teams’ parts, the ball and the attack, and go back to what was found?')) void people.change(() => resetSelection(work.id)); }}>Drop every correction</Button></div>
          </Section>
        ) : null}
        <Raw title="The teams’ record" value={saved.teams} />
        <Raw title="The whole selection" value={people.status} />
      </Column>
      <Column wide={2}>
        <Section title="How close each call was">
          <Table label="How close each call was" rows={[...(t?.members ?? [])].sort((p, q) => (p.margin ?? 2) - (q.margin ?? 2))} keyOf={(p) => p.key} current={work.current} onPick={(p) => work.pick(p.key)} columns={[
            { head: 'Who', cell: (p) => work.nameOf(p.key) },
            { head: 'ID', cell: (p) => p.key },
            { head: 'Team', cell: (p) => `${teamLetter(p.team)}${p.source === 'corrected' ? `, by hand (found ${teamLetter(p.automatic_team)})` : ''}` },
            { head: 'Margin', right: true, cell: (p) => <span className={p.uncertain ? 'dev-bad' : undefined}>{num(p.margin)}</span>, tip: '0: as near to both kits. 1: on its own' },
            { head: 'To A, to B', right: true, cell: (p) => (p.distances === null ? '–' : p.distances.map((d) => d.toFixed(2)).join(', ')) },
            { head: 'Shirt', cell: (p) => <Shirt colour={p.colour} /> },
            { head: 'Settled by', cell: (p) => (person(p.key)?.team_from === 'tracks' ? 'the frames around' : p.fitted ? 'this frame, used to find the kits' : 'this frame') },
            { head: 'In neither because', long: true, cell: (p) => (p.reason ? REASON_LABEL[p.reason] : '') },
          ]} />
        </Section>
      </Column>
      <Column wide={2}>
        <Section title="Why each has their part">
          <Table label="Why each has their part" rows={[...(selection?.members ?? [])].sort((p, q) => (p.depth_m ?? 999) - (q.depth_m ?? 999))} keyOf={(p) => p.key} current={work.current} onPick={(p) => work.pick(p.key)} columns={[
            { head: 'Who', cell: (p) => work.nameOf(p.key) },
            { head: 'Part', cell: (p) => (p.role === null ? 'none' : ROLE_LABEL[p.role]) },
            { head: 'From goal', right: true, cell: (p) => m(p.depth_m) },
            { head: 'Set by', cell: (p) => (p.source === 'corrected' ? `hand (found: ${p.automatic_role === null ? 'none' : ROLE_LABEL[p.automatic_role].toLowerCase()})` : 'the system') },
            { head: 'Why', long: true, cell: (p) => (p.reason === null ? '' : work.say(p.reason)) },
          ]} />
          <p className="keys note"><span><kbd>P</kbd> <kbd>A</kbd> <kbd>D</kbd> <kbd>N</kbd> make whoever is picked the passer, an attacker, a defender or neither</span></p>
        </Section>
      </Column>
    </Columns>
  );
}
