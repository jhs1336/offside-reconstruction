/** The Offside step, measured: every margin and what makes it uncertain, what sets the line, how the ball was read, and what the scene rests on. */
import { SOURCE_LABEL } from '../../../offside/margins';
import type { AttackerMargin, OffsideStatus } from '../../../offside/offside-api';
import { objectFacts, STATE_LABEL } from '../../../scene/final-scene';
import { setBall } from '../../../selection/selection-api';
import { storedSceneUrl, storeFinalScene } from '../../../world/scene-api';
import { VERDICT } from '../../format';
import { Button, Facts, Section } from '../../ui/controls';
import { at, cm, m, num, pct, px, when, words, within } from '../format';
import type { StepProps } from '../IncidentTools';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct } from '../use-read';

const BASIS = { measured: 'measured', partly: 'partly assumed', assumed: 'assumed' } as const;
const lineOf = (r: OffsideStatus['result']) => (r?.line ? `${m(r.line.goal_distance_m, 3)} from goal, by ${words(r.line.set_by)}` : 'none');
const marginOf = (a: AttackerMargin | undefined) => (a ? `${cm(a.margin_m)} ±${cm(a.uncertainty.range_m)}, ${VERDICT[a.classification].toLowerCase()}` : 'not an attacker');

export function OffsideStep({ work }: StepProps) {
  const { offside, inputs, result, attacker: a, scene3d: scene } = work;
  const { busy, error, act } = useAct();
  const ball = inputs?.ball ?? null;
  const read = scene?.world.objects.find((o) => o.kind === 'ball')?.ball ?? null;
  const t = read?.trajectory ?? null;
  const own = offside?.automatic ?? null;
  const stored = work.scene.status;
  return (
    <Columns>
      <Column wide={3}>
        <Section title="Every attacker">
          <Table label="Every attacker" rows={result?.attackers ?? []} keyOf={(x) => x.key} current={a?.key} onPick={(x) => work.pick(x.key)} none="Nobody to measure." columns={[
            { head: 'Who', cell: (x) => work.nameOf(x.key) },
            { head: 'Margin', right: true, cell: (x) => cm(x.margin_m) },
            { head: '±95%', right: true, cell: (x) => cm(x.uncertainty.range_m) },
            { head: 'Beyond it', right: true, cell: (x) => pct(x.chance_beyond, 1), tip: 'The chance of being beyond the line' },
            { head: 'Verdict', cell: (x) => VERDICT[x.classification] },
            { head: 'At their', cell: (x) => `${x.leading.point.part}${x.leading.point.origin && x.leading.point.origin !== 'reconstructed' ? `, ${x.leading.point.origin}` : ''}` },
            { head: 'Feet alone', right: true, cell: (x) => cm(x.feet_margin_m) },
            { head: 'An arm', right: true, cell: (x) => cm(x.arm_beyond_m), tip: 'How much further an arm reaches, which does not count' },
            { head: 'Place, pose', right: true, cell: (x) => `±${cm(x.sigma_position_m)}, ±${cm(x.sigma_pose_m)}`, tip: 'One standard deviation each' },
            { head: 'Measured on', cell: (x) => `${x.geometry}, ${x.points.toLocaleString()} points` },
          ]} />
          <Notes of={result?.cautions.map(work.say)} />
        </Section>
        <Section title="Every opponent, from the goal">
          <Table label="Every opponent" rows={inputs?.opponents ?? []} keyOf={(o) => o.key} current={work.current} onPick={(o) => work.pick(o.key)} none="Nobody." columns={[
            { head: 'Who', cell: (o) => work.nameOf(o.key) },
            { head: 'From goal', right: true, cell: (o) => m(o.goal_distance_m, 3) },
            { head: 'Off by', right: true, cell: (o) => `±${cm(o.sigma_m)}` },
            { head: 'Place, pose', right: true, cell: (o) => `±${cm(o.sigma_position_m)}, ±${cm(o.sigma_pose_m)}` },
            { head: 'At their', cell: (o) => o.goal_side.part },
            { head: 'Measured on', cell: (o) => `${o.geometry}, ${o.points.toLocaleString()} points` },
            { head: 'Counts because', long: true, cell: (o) => work.say(o.reason) },
          ]} />
          {inputs?.second_last ? <p className="note">Second-last: {inputs.second_last.status}. {work.say(inputs.second_last.reason)}{inputs.second_last.close.length > 0 ? ` Close to it: ${inputs.second_last.close.map(work.nameOf).join(', ')}.` : ''}</p> : null}
          {inputs?.hidden ? <p className="note">Out of view: {inputs.hidden.count} ({inputs.hidden.source === 'corrected' ? `set by hand, found ${inputs.hidden.automatic_count}` : 'found'}). {inputs.hidden.reason}</p> : null}
          <Notes of={inputs?.warnings.map(work.say)} />
        </Section>
      </Column>
      {a !== null ? (
        <Column>
          <Section title={`Why ±${cm(a.uncertainty.range_m)}`} aside={<span className="note">{work.nameOf(a.key)}</span>}>
            <Table label="Where the uncertainty comes from" rows={a.uncertainty.components} keyOf={(c) => c.source} columns={[
              { head: 'From', cell: (c) => <>{SOURCE_LABEL[c.source]}<br /><small>{BASIS[c.basis]}</small></> },
              { head: 'One sigma', right: true, cell: (c) => `±${cm(c.sigma_m)}` },
            ]} />
            <Facts rows={[['Together', `±${cm(a.uncertainty.sigma_m)}`], ['95%', `±${cm(a.uncertainty.range_m)}`], ['Changes by', a.uncertainty.rate_m_s === null ? '–' : `${cm(a.uncertainty.rate_m_s * 0.04)} in 0.04 s`]]} />
            <Notes of={a.uncertainty.components.map((c) => c.detail)} />
          </Section>
          <Section title="Each part">
            <Table label="Each part" rows={a.parts} keyOf={(p) => p.point.part} columns={[{ head: 'Part', cell: (p) => p.point.part }, { head: 'Margin', right: true, cell: (p) => cm(p.margin_m) }, { head: 'Sure', cell: (p) => p.point.confidence ?? '–' }, { head: 'x, y, z', right: true, cell: (p) => at(p.point.world_m, 2) }]} />
          </Section>
        </Column>
      ) : null}
      <Column>
        <Section title="The line">
          <Facts rows={[
            ['Where', lineOf(result)], ['x', m(result?.line?.world_x_m, 3)], ['Moved by hand', m(result?.line?.moved_m, 3)], ['Both ball and opponent known', result?.line ? (result.line.complete ? 'yes' : 'no') : '–'], ['Opponent at', m(result?.line?.second_last_attack_x_m, 3)], ['Ball at', m(result?.line?.ball_attack_x_m, 3)],
            ['Goal line', inputs?.attack ? `x ${m(inputs.attack.goal_line_x_m, 2)}, ${inputs.attack.goal_line_known ? 'known' : 'assumed'}` : '–'], ['Goal side in view to', m(inputs?.goal_side_in_view)], ['Bodies', `${inputs?.approach ?? 'none'}, ${inputs?.align === 'ground' ? 'moved to the feet' : 'as in the picture'}`],
          ]} />
          {own !== null && offside !== null ? (
            <>
              <h3>Without the corrections</h3>
              <Facts rows={[['The line', lineOf(own.result)], a !== null ? [work.nameOf(a.key), marginOf(own.result?.attackers.find((x) => x.key === a.key))] : null]} />
              <h3>The corrections</h3>
              <Notes of={offside.corrections.map((c) => work.say(c.text))} />
              <Notes of={own.notes.map(work.say)} />
            </>
          ) : null}
        </Section>
        <Section title="The ball">
          {ball !== null ? <Facts rows={[['At', at(ball.world_m, 2)], ['Height', `${m(ball.height_m)}${within(ball.height_sigma_m ?? ball.height_doubt_m)}`], ['Height checked against', ball.at_foot_of === null ? '–' : `${work.say(ball.at_foot_of)}’s foot`], ['Read as', `${ball.state ?? '–'}, by ${words(ball.method ?? '–')}`], ['Off by', ball.sigma_m === null ? '–' : `±${cm(ball.sigma_m)} along the pitch`], ['If it were on the ground', m(ball.on_ground_attack_x_m, 3)], ['Ahead of the second-last', cm(ball.ahead_of_second_last_m)]]} /> : <p className="note">Not used.</p>}
          {read !== null ? (
            <>
              <h3>Every reading of its height</h3>
              <Table label="Every reading of its height" rows={read.hypotheses} keyOf={(h) => h.kind} columns={[{ head: 'From', cell: (h) => words(h.kind) }, { head: 'Height', right: true, cell: (h) => `${m(h.height_m)}${within(h.sigma_m)}` }, { head: '', long: true, cell: (h) => h.detail }, { head: '', right: true, cell: (h) => (h.height_m === null ? null : <Button disabled={work.people.busy} tip="Set by hand to this. It is undone in Players" onClick={() => void work.people.change(() => setBall(work.id, { height_m: h.height_m! }))}>Use</Button>) }]} />
            </>
          ) : null}
          {t !== null ? <><h3>Its path</h3><Facts rows={[['It', `${t.model}${t.pieces.length > 1 ? ` (${t.pieces.join(', then ')})` : ''}`], ['Changes', t.changes?.map((c) => `${c.kind}${c.part === null ? '' : `, ${work.say(c.key ?? '')}’s ${c.part}`} at ${c.time_s.toFixed(2)} s`).join('; ') || '–'], ['Off the pitch', read?.off_pitch == null ? '–' : `${Math.round(read.off_pitch * 100)}%`], ['Speed', `${t.speed_m_s.toFixed(1)} m/s`], ['Frames', `${t.frames[0]} to ${t.frames[1]}, ${t.observations} found, ${t.outliers} left out`], ['Fits to', `${px(t.rms_px)} RMS`], ['For flight', num(t.flight_evidence, 1)]]} /></> : null}
          <Notes of={[...(read?.notes ?? []), ...(ball?.notes ?? [])]} />
        </Section>
      </Column>
      <Column>
        <Section title="What the scene rests on">
          <Facts rows={(scene?.components ?? []).map((c) => [c.label, <span key={c.name} data-tip={STATE_LABEL[c.state]} className={c.state === 'missing' ? 'dev-bad' : undefined}>{c.detail}</span>] as const)} />
          <h3>What does not fit</h3>
          {scene?.checks.length ? scene.checks.map((c) => <p key={`${c.kind} ${c.keys.join()}`} className="note">{c.severity === 'warning' ? <em>{work.say(c.detail)}</em> : work.say(c.detail)}</p>) : <p className="note">Nothing.</p>}
          <Notes of={scene?.world.warnings} />
        </Section>
        {scene !== null && work.current !== null ? <Section title={work.nameOf(work.current)} aside={<code>{work.current}</code>}><Facts rows={objectFacts(scene, work.current)} /></Section> : null}
        <Section title="Keep this scene">
          <p className="note">{stored?.stored_at ? `Kept ${when(stored.stored_at)}, ${stored.stored_current ? 'and still the same' : 'and out of date'}.` : 'Not kept yet.'} The app always works it out anew.</p>
          <div className="actions"><Button disabled={busy !== null || scene === null} onClick={() => void act('store', () => storeFinalScene(work.id, 'auto')).then(work.scene.reload)}>Keep it with its bodies</Button>{stored?.stored_at ? <a className="button" href={storedSceneUrl(work.id)} target="_blank" rel="noreferrer">Open the kept one</a> : null}</div>
          <Problem text={error} />
        </Section>
        <Raw title="The whole estimate" value={offside} />
        <Raw title="The whole scene" value={scene} />
      </Column>
    </Columns>
  );
}
