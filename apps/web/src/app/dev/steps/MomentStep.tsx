/** The Moment step, measured: the frame exactly, every touch that was found and why, and the searches behind them. */
import { useState } from 'react';
import { actionLabel, evidenceLabel, isActive, PART_LABEL, visibleTouches, type TouchRecord } from '../../../passes/pass-scan-api';
import { updateAnnotations } from '../../../video/incidents-api';
import { clock, plural } from '../../format';
import type { Work } from '../../incident/work';
import type { Moment } from '../../moment/use-moment';
import { Button, Check, Facts, IconButton, NumberField, Section } from '../../ui/controls';
import { reloadApp } from '../door';
import { at, bytes, num, pct, when } from '../format';
import { setDev, useDev } from '../store';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct } from '../use-read';

function Frame({ work, moment: m }: { readonly work: Work | null; readonly moment: Moment }) {
  const { timeline } = m;
  const incident = work?.incident ?? null;
  const t = incident?.timing;
  const base = m.details?.time_base ?? t?.time_base;
  const gap = (to: number) => (timeline?.times[to] === undefined ? '–' : `${(Math.abs(timeline.times[to] - timeline.times[m.frame]) * 1000).toFixed(1)} ms`);
  const c = incident?.candidate;
  const v = incident?.video;
  const check = work?.video.verification;
  return (
    <>
      {timeline !== null ? (
        <Section title="The frame on screen">
          <Facts rows={[
            ['Frame', `${m.frame} of ${m.count - 1}`],
            ['PTS', timeline.pts[m.frame]],
            ['Time', `${timeline.times[m.frame]?.toFixed(6)} s`],
            ['Time base', base ? `${base.numerator}/${base.denominator}` : '–'],
            ['To the frame before, after', `${gap(m.frame - 1)}, ${gap(m.frame + 1)}`],
          ]} />
        </Section>
      ) : null}
      {incident !== null && t && v ? (
        <Section title="The incident">
          <Facts rows={[
            ['Chosen frame', `${t.frame_index}, PTS ${t.pts}`],
            ['Exact time', `${t.time_exact} s`],
            ['Chosen', incident.selection_method === 'automatic_candidate_confirmed' ? 'from a pass that was found' : 'by hand'],
            c ? ['Suggested', `frame ${c.suggested_frame_index}, ${c.offset_frames === 0 ? 'taken' : `${c.offset_frames > 0 ? '+' : ''}${c.offset_frames} chosen`}, ${pct(c.confidence)} sure${c.chosen_probability != null ? `, this frame ${pct(c.chosen_probability)}` : ''}`] : null,
            ['Made', when(incident.created_at)],
            ['ID', <code key="i">{incident.id}</code>],
            ['Picture', <code key="s">{incident.frame_image.pixel_sha256.slice(0, 16)}</code>],
          ]} />
          {check ? <Facts rows={[['Video now', `${check.status}${check.same_pixels === null ? '' : check.same_pixels ? ', same pixels' : ', other pixels'}`]]} /> : null}
          <Notes of={check?.messages} />
        </Section>
      ) : null}
      {v ? (
        <Section title="The video">
          <Facts rows={[
            ['File', v.source_path], ['ID', <code key="v">{v.video_id}</code>], ['Size', bytes(v.size_bytes)],
            ['Picture', `${v.width} × ${v.height}, ${v.pixel_format ?? 'unknown format'}`], ['Coded', `${v.codec_name} in ${v.container_format}, stream ${v.stream_index}`],
            ['Frame rate', `${num(t?.measured_frame_rate, 4)}${t?.is_variable_frame_rate ? ', varies' : ''}`],
            ['First frame', `PTS ${t?.first_frame_pts ?? '–'}, stream from ${t?.stream_start_pts ?? '–'}`],
            m.details ? ['Shown for', `${num(m.details.presented_duration_s, 3)} s, sound ${m.details.has_audio ? 'yes' : 'no'}`] : null,
          ]} />
        </Section>
      ) : null}
    </>
  );
}

function Ranked({ moment: m, touch }: { readonly moment: Moment; readonly touch: TouchRecord }) {
  const r = touch.refinement;
  if (!r) return <Section title="Frames of this touch"><p className="note">Its search was made before the frames round a touch were ranked.</p></Section>;
  const peak = Math.max(...r.frames.map((f) => f.probability), 1e-6);
  return (
    <Section title="Frames of this touch">
      <div className="dev-bars" role="group" aria-label="How likely each frame is">
        {r.frames.map((f) => <button key={f.frame_index} type="button" aria-label={`Frame ${f.frame_index}: ${pct(f.probability)}`} data-tip={`${f.frame_index}: ${pct(f.probability)}`} aria-pressed={f.frame_index === m.frame} style={{ '--share': `${Math.max(2, (100 * f.probability) / peak)}%` } as React.CSSProperties} onClick={() => m.goTo(f.frame_index)} />)}
      </div>
      <Table label="Frames of this touch" rows={r.frames} keyOf={(f) => String(f.frame_index)} current={String(m.frame)} onPick={(f) => m.goTo(f.frame_index)} columns={[
        { head: 'Frame', cell: (f) => f.frame_index },
        { head: 'Likely', right: true, cell: (f) => pct(f.probability, 1) },
        { head: 'Path breaks', right: true, cell: (f) => pct(f.break_probability) },
        { head: 'Spotter', right: true, cell: (f) => num(f.spotter) },
        { head: 'What it shows', long: true, cell: evidenceLabel },
      ]} />
      <Facts rows={[['Found first at', touch.stage1_frame_index ?? touch.frame_index], ['Contact time', num(r.contact_time, 2)], ['Faint detections used', r.weak_detections], ['Model', r.model]]} />
    </Section>
  );
}

function Searches({ moment: m }: { readonly moment: Moment }) {
  const { scans } = m;
  const [from, setFrom] = useState<number | null>(null);
  const [to, setTo] = useState<number | null>(null);
  const [players, setPlayers] = useState(true);
  const pts = m.timeline?.pts ?? null;
  const [first, last] = [from ?? Math.max(0, m.frame - 125), to ?? Math.min(m.count - 1, m.frame + 125)];
  const record = scans.status?.record;
  return (
    <>
      <Section title="Searches">
        <Table label="Searches" rows={scans.scans} keyOf={(s) => s.id} current={scans.selectedId} onPick={(s) => scans.select(s.id)} none="None on this video yet." columns={[
          { head: 'Frames', cell: (s) => (s.whole_video ? 'All' : `${s.first_frame_index} to ${s.last_frame_index}`) },
          { head: 'State', cell: (s) => (s.state === 'running' ? `${s.progress.stage ?? 'running'} ${s.progress.done_frames}/${s.progress.total_frames}` : s.state) },
          { head: 'Shown', right: true, cell: (s) => `${s.shown} of ${s.touches}` },
          { head: 'Made', cell: (s) => when(s.created_at) },
        ]} />
        {scans.selectedId !== null ? (
          <div className="actions">
            <Button disabled={scans.busy || scans.scans.some((s) => s.id === scans.selectedId && isActive(s.state))} onClick={() => { if (window.confirm('Delete this search and what it found? This cannot be undone.')) void scans.remove(); }}>Delete this search</Button>
          </div>
        ) : null}
        <Notes of={record?.warnings} />
        <Problem text={scans.error} />
      </Section>
      <Section title="Search again">
        <div className="setting"><span>From frame</span><NumberField label="From frame" unit="" digits={0} max={m.count - 1} value={first} onSet={(v) => setFrom(v === null ? null : Math.round(v))} /></div>
        <div className="setting"><span>To frame</span><NumberField label="To frame" unit="" digits={0} max={m.count - 1} value={last} onSet={(v) => setTo(v === null ? null : Math.round(v))} /></div>
        <Check label="Look at the players’ feet" on={players} onChange={setPlayers} />
        <div className="actions"><Button disabled={pts === null || scans.busy || last <= first} onClick={() => void scans.start({ start_pts: pts![first], end_pts: pts![last], players })}>Find passes</Button></div>
      </Section>
    </>
  );
}

/** Points marked on the frame. The app keeps them, and does nothing with them. */
function Points({ work }: { readonly work: Work }) {
  const picking = useDev((s) => s.picking === 'point');
  const point = useDev((s) => s.point);
  const [label, setLabel] = useState('');
  const { busy, error, act } = useAct();
  const { incident } = work;
  if (incident === null) return null;
  const points = incident.annotations.points.map(({ label: name, x, y }) => ({ label: name, x, y }));
  const save = (to: typeof points) => void act('points', async () => {
    await updateAnnotations(incident.id, { note: incident.annotations.note, points: to });
    setDev({ picking: null, point: null });
    reloadApp();
  });
  return (
    <Section title="Labelled points">
      {incident.annotations.points.map((p, i) => (
        <div key={p.id} className="setting"><span>{p.label}<br />{p.x.toFixed(1)}, {p.y.toFixed(1)}</span><span className="pair"><IconButton icon="remove" label={`Remove ${p.label}`} disabled={busy !== null} onClick={() => save(points.filter((_, j) => j !== i))} /></span></div>
      ))}
      {points.length === 0 ? <p className="note">None on this frame.</p> : null}
      {picking ? (
        <>
          <p className="note">{point === null ? 'Go to any later step and click the spot on the footage.' : `At ${at(point)}.`}</p>
          <input className="field" aria-label="What the point is" placeholder="What it is" maxLength={80} value={label} onChange={(e) => setLabel(e.target.value)} />
          <div className="actions">
            <Button disabled={point === null || label.trim() === '' || busy !== null} onClick={() => save([...points, { label: label.trim(), x: point![0], y: point![1] }])}>Save point</Button>
            <Button kind="quiet" onClick={() => setDev({ picking: null, point: null })}>Cancel</Button>
          </div>
        </>
      ) : <div className="actions"><Button onClick={() => setDev({ picking: 'point', point: null })}>Add a point</Button></div>}
      <Problem text={error} />
    </Section>
  );
}

export function MomentStep({ work, moment: m }: { readonly work: Work | null; readonly moment: Moment }) {
  const touches = visibleTouches(m.scans.status?.touches ?? [], { passesOnly: false, lowConfidence: true });
  const choose = (touch: TouchRecord) => {
    const pass = m.scans.status?.passes?.find((p) => p.touch_id === touch.id) ?? null;
    m.choose({ scanId: m.scans.selectedId!, touch, pass, likely: touch.shown });
  };
  const chosen = m.chosen?.touch ?? null;
  return (
    <Columns>
      <Column><Frame work={work} moment={m} />{work !== null ? <Points work={work} /> : null}</Column>
      <Column wide={2}>
        <Section title="Every touch" aside={<span className="count">{touches.length > 0 ? plural(touches.length, 'touch', 'touches') : null}</span>}>
          <Table label="Every touch" rows={touches} keyOf={(t) => t.id} current={chosen?.id} onPick={choose} none="No search has found any here yet." columns={[
            { head: 'Time', cell: (t) => clock(m.time(t.frame_index)) },
            { head: 'Frame', right: true, cell: (t) => t.frame_index },
            { head: 'What', cell: (t) => `${t.action ? actionLabel(t.action) : t.kind}${t.onset ? ', from rest' : ''}` },
            { head: 'Sure', right: true, cell: (t) => <span className={t.shown ? undefined : 'note'}>{pct(t.confidence)}</span> },
            { head: 'With', cell: (t) => (t.part === null ? '–' : `${PART_LABEL[t.part] ?? t.part} ${num(t.distance)}`), tip: 'The part nearest the ball, and how far from it in body heights' },
            { head: 'Speed', right: true, cell: (t) => `${num(t.speed_in_ms, 0)} → ${num(t.speed_out_ms, 0)}`, tip: 'Metres a second, before and after' },
            { head: 'Turn', right: true, cell: (t) => num(t.angle_deg, 0, '°') },
            { head: 'Gain', right: true, cell: (t) => num(t.gain, 1), tip: 'How much better two paths fit than one' },
            { head: 'Spotter', right: true, cell: (t) => num(t.spotter_score) },
            { head: 'Frame from', cell: (t) => t.frame_source },
          ]} />
        </Section>
      </Column>
      {chosen !== null ? <Column wide={2}><Ranked moment={m} touch={chosen} /></Column> : null}
      <Column><Searches moment={m} /><Raw title="The search as it is saved" value={m.scans.status} />{work !== null ? <Raw title="The incident’s record" value={work.incident} /> : null}</Column>
    </Columns>
  );
}
