import { confirmFound, takeBack } from '../../selection/selection-api';
import { FOOTBALL_STANDARDS, LENGTH_RANGE, WIDTH_RANGE, type FootballStandard } from '../../calibration/field-settings-api';
import { Alert, Button, Facts, Fold, IconButton, NumberField, Section, Segments, Select, Setting, Working } from '../ui/controls';
import { plural } from '../format';
import { USUAL } from './activity';
import { PitchPicker } from './PitchPicker';
import { stageIn } from './plan';
import { JUST_STARTED } from './run';
import { Running } from './Running';
import { ENOUGH } from './use-pitch';
import { forUser } from './warnings';
import type { WorkProps } from './work';

/** Further than this off a painted line (px in a frame 1280 wide) can be seen, and is worth a look. */
const FAR_OFF = 6;

/** Everything that can be marked, by name: the map's corners and lines without having to point. */
function PickByName({ work }: WorkProps) {
  const { pitch, tool, setTool, take } = work;
  const value = tool?.id === 'line' || tool?.id === 'corner' ? (tool.is ?? '') : '';
  const named = (all: readonly (readonly [string, string])[]) => all.map(([id, name]) => [id, pitch.isDrawn(id) ? `✓ ${name}` : name] as const);
  return (
    <Select
      label="Pick a line or corner by name"
      value={value}
      options={[['', 'Pick one by name'], ...named(pitch.choices.line), ...named(pitch.choices.point)]}
      onChange={(id) => (id === '' ? setTool(null) : take({ kind: pitch.choices.line.some(([l]) => l === id) ? 'line' : 'point', id }))}
    />
  );
}

/** How many are still needed, or what would steady the fit most. */
function Advice({ work }: WorkProps) {
  const { pitch, take, setLit } = work;
  if (pitch.mode !== 'manual') return pitch.drawn.length > 0 ? null : <p className="note">Nothing. Where a blue line is off, drag one of its rings onto the paint, or click the line and draw along the painted one. The rest follows.</p>;
  // The corners up on a goal place the camera, not the lines.
  const up = new Set(pitch.corners.filter((c) => c.up > 0).map((c) => c.id));
  const named = pitch.drawn.filter((d) => d.is !== null && !up.has(d.is)).length;
  if (named < ENOUGH) {
    return <p className="note">{named === 0 ? `Place ${ENOUGH} or more lines or corners, not all in one direction. Pick them on the map.` : `${plural(ENOUGH - named, 'more line or corner', 'more lines or corners')} to go, not all in one direction.`}</p>;
  }
  if (pitch.fit === null && !pitch.pending) return <p className="note"><em>These do not fix the pitch yet.</em> Add one that runs another way, or lies further off.</p>;
  const next = pitch.best;
  if (next === null) return null;
  return (
    <p className="note">
      Would help most:{' '}
      <button type="button" className="link" onClick={() => take({ kind: 'point', id: next.id })} onPointerEnter={() => setLit(next.id)} onPointerLeave={() => setLit(null)}>{next.name}</button>
    </p>
  );
}

export function PitchList({ work }: WorkProps) {
  const { pitch, lit, setLit, take } = work;
  const name = new Map(pitch.markings.map((m) => [m.id, m]));
  const found = (pitch.fit?.found ?? []).filter((f) => name.has(f.id));
  const light = (id: string | null) => ({ onPointerEnter: () => setLit(id), onPointerLeave: () => setLit(null), onFocus: () => setLit(id), onBlur: () => setLit(null) });
  const far = FAR_OFF * (work.width / 1280);
  const pixels = (px: number | null) => (px === null ? '' : px > far ? <em>{px.toFixed(1)} px</em> : `${px.toFixed(1)} px`);
  const fitted = (
    <Section title={pitch.mode === 'automatic' ? 'Lines found' : 'Lines it fits'} aside={found.length ? <span className="count">{found.length}</span> : null}>
      {pitch.pending && pitch.fit === null ? <Working label={pitch.mode === 'automatic' ? 'Finding the pitch lines' : 'Fitting what you drew'} usual={pitch.mode === 'automatic' ? 'The first time takes longer' : undefined} /> : null}
      {found.length ? (
        <ul className="rows">
          {found.map((f) => {
            const m = name.get(f.id)!;
            return (
              <li key={f.id}>
                <button type="button" className="row" data-hover={lit === f.id || undefined} data-tip={m.straight ? 'Draw along it yourself' : undefined} {...light(f.id)} onClick={m.straight ? () => take({ kind: 'line', id: f.id }) : undefined}>
                  <span>{m.name}</span>
                  <small>{pixels(f.px)}</small>
                </button>
              </li>
            );
          })}
        </ul>
      ) : !pitch.pending ? <p className="note">None yet.</p> : null}
    </Section>
  );
  const placed = (
    <Section title="Placed by you" aside={pitch.drawn.length ? <IconButton icon="remove" label="Remove everything you placed" onClick={pitch.clear} /> : null}>
      {pitch.drawn.length ? (
        <ol className="drawn">
          {pitch.drawn.map((d, i) => {
            const choices = pitch.choices[d.kind];
            const off = d.is === null ? undefined : pitch.fit?.off.get(d.is);
            const missed = d.is !== null && pitch.fit?.missed.has(d.is);
            const picked = d.n === pitch.picked;
            return (
              <li key={d.n} data-picked={picked || undefined} data-missed={missed || undefined} data-unnamed={d.is === null || undefined} {...light(d.is)}>
                <b>{i + 1}</b>
                {picked || d.is === null
                  ? <Select label={d.kind === 'line' ? 'Which line this is' : 'Which corner this is'} value={d.is ?? ''} onChange={(id) => pitch.name(d.n, id)} options={d.is === null ? [['', d.kind === 'line' ? 'Which line is this?' : 'Which corner is this?'], ...choices] : choices} />
                  : <button type="button" className="drawn__name" data-tip="Pick it" onClick={() => pitch.pick(d.n)}>{pitch.nameOf(d.is)}</button>}
                <small>{off ? pixels(off.px) : ''}</small>
                <IconButton icon="remove" label="Remove it" keys="Del" onClick={() => pitch.remove(d.n)} />
                {missed ? <p className="note"><em>The rest does not agree with this one.</em></p>
                  : picked && off?.alone != null ? <p className="note">The others alone would put it {off.alone.toFixed(1)} px away.</p> : null}
              </li>
            );
          })}
        </ol>
      ) : null}
      <Advice work={work} />
      <PickByName work={work} />
      {pitch.drawn.length ? <p className="note keys"><span><kbd>Arrows</kbd> move the picked one by a pixel</span><span><kbd>Shift</kbd> by ten</span></p> : null}
    </Section>
  );
  // By hand, what is placed is what the pitch is made from.
  return pitch.mode === 'manual' ? <>{placed}{fitted}</> : <>{fitted}{placed}</>;
}

export function PitchDetails({ work }: WorkProps) {
  const { pitch, tool, setTool, follow } = work;
  const { settings, fit } = pitch;
  const saved = stageIn(work.plan, 'pitch');
  const around = pitch.lookingAround ? <Running label="Following the camera" run={follow.running?.run ?? JUST_STARTED} usual={USUAL.camera} onStop={() => work.stop('camera')} /> : null;
  const camera = fit?.camera?.pose ? fit.camera : null;
  const { people } = work;
  const confirmed = !pitch.unsaved && people.status?.confirmed?.pitch === 'said';
  const confirm = async () => {
    if (!pitch.unsaved || (await pitch.save())) await people.change(() => confirmFound(work.id, 'pitch'));
  };
  const behind = camera?.pose && fit ? (work.side > 0 ? camera.pose.position_m[2] - fit.dimensions.width : -camera.pose.position_m[2]) : null;
  return (
    <>
      {/* First, so that it stays where it is while what is said about the fit changes. */}
      {work.dimensions !== null ? <PitchPicker work={work} /> : null}
      <Section>
        {around !== null ? (
          <Alert title="Not sure enough yet">
            <p>This frame alone leaves some doubt, so the frames around it are being looked at too.</p>
            {around}
          </Alert>
        ) : pitch.failed ? (
          <Alert tone="bad" title="No pitch was found">
            <p>Too few painted lines were recognised in this frame.</p>
            <Button onClick={() => pitch.setMode('manual')}>Place them by hand</Button>
          </Alert>
        ) : pitch.error ? (
          <Alert tone="bad" title="That did not work">
            <p>{pitch.error}</p>
            <div className="actions">
              <Button disabled={pitch.pending || pitch.saving} onClick={pitch.tryAgain}>Try again</Button>
              {pitch.mode === 'automatic' ? <Button onClick={() => pitch.setMode('manual')}>Place them by hand</Button> : null}
            </div>
          </Alert>
        ) : fit && confirmed ? (
          <Alert tone="ok" title="Confirmed by you">
            <p>The blue lines sit on the painted ones.</p>
            <div className="actions"><Button kind="quiet" disabled={people.busy} onClick={() => void people.change(() => takeBack(work.id, 'pitch'))}>Undo confirmation</Button></div>
          </Alert>
        ) : fit ? (
          <Alert tone={fit.verdict.tone} title={fit.verdict.title}>
            <p>{fit.verdict.text}</p>
            {fit.confirmable && !pitch.pending ? (
              <>
                <p>If every blue line sits on a painted one, confirm it.</p>
                <div className="actions"><Button disabled={(pitch.unsaved && !pitch.canSave) || people.busy} onClick={() => void confirm()}>Confirm pitch</Button></div>
              </>
            ) : null}
          </Alert>
        ) : <p className="note">{pitch.pending && pitch.mode === 'automatic' ? 'Looking for the painted lines.' : (pitch.byHandOnly ?? 'Pick a corner or a line on the map, then place it on the footage.')}</p>}
        {people.error !== null ? <Alert tone="bad" title="That did not work"><p>{people.error}</p></Alert> : null}
        {/* That nothing checks the marks is what the verdict above says. */}
        {forUser('pitch', (fit?.warnings ?? []).filter((w) => !/fit any homography exactly/.test(w))).map((w) => <p key={w} className="note">{w}</p>)}
        {fit !== null && !pitch.pending && camera === null ? <p className="note"><em>No camera could be worked out from this:</em> there will be no bodies, and no heights. A corner of the goal, top or bottom, usually settles it.</p> : null}
        {!pitch.unsaved && !pitch.pending && !confirmed && work.looks.pitch && saved?.reason ? (
          <Alert title="This can be better">
            <p>{saved.reason}</p>
            <Button onClick={pitch.fitAgain}>Fit it again</Button>
          </Alert>
        ) : null}
        {pitch.unnamed ? <p className="note"><em>Say which line each drawing follows, in the list or by clicking it on the map.</em></p> : null}
        {pitch.revert ? <div className="actions"><Button kind="quiet" onClick={pitch.revert}>Revert to saved</Button></div> : null}
      </Section>
      <Section title="This pitch">
        <div className="setting">
          <span>Lines</span>
          <Segments label="How the lines are found" value={pitch.mode} disabled={pitch.byHandOnly !== null} options={[['automatic', 'Automatic'], ['manual', 'Manual']]} onChange={pitch.setMode} />
        </div>
        <Setting
          label="Type"
          value={settings.football ?? 'soccer'}
          disabled={settings.busy}
          options={[['soccer', 'Football (soccer)'], ...FOOTBALL_STANDARDS.map((s) => [s.id, `On a ${s.label} field`] as const)]}
          onChange={(v) => settings.setFootball(v === 'soccer' ? null : (v as FootballStandard))}
        />
        <div className="setting">
          <span>Size</span>
          <span className="pair">
            <NumberField label="Length, metres" value={settings.length} digits={1} unit="×" min={LENGTH_RANGE[0]} max={LENGTH_RANGE[1]} placeholder={fit ? fit.dimensions.length.toFixed(0) : '105'} disabled={settings.busy} onSet={(v) => settings.setSize(v, settings.width)} />
            <NumberField label="Width, metres" value={settings.width} digits={1} min={WIDTH_RANGE[0]} max={WIDTH_RANGE[1]} placeholder={fit ? fit.dimensions.width.toFixed(0) : '68'} disabled={settings.busy} onSet={(v) => settings.setSize(settings.length, v)} />
          </span>
        </div>
        {fit ? <p className="note">{fit.size}. Fill only if certain.</p> : null}
        <div className="setting">
          <span>Line colour</span>
          <span className="colours">
            {settings.colours.map((c) => <button key={c} type="button" aria-label={`Stop using ${c}`} data-tip="Remove" style={{ background: c }} onClick={() => settings.setColours(settings.colours.filter((x) => x !== c))} />)}
            {settings.colours.length === 0 ? <span>Any</span> : null}
            <IconButton icon="picker" label="Only use lines of one colour: pick it from the frame" on={tool?.id === 'colour'} disabled={settings.full || settings.busy} onClick={() => setTool(tool?.id === 'colour' ? null : { id: 'colour' })} />
          </span>
        </div>
        {settings.sampled ? <p className="note"><em>{settings.sampled}</em></p> : null}
        {pitch.mode === 'automatic' && fit ? <div className="actions"><Button tip="If the left and right goals are the wrong way round" onClick={pitch.swapEnds}>Swap ends</Button></div> : null}
      </Section>
      {camera?.pose && camera.intrinsics ? (
        <Fold title="Camera">
          <Facts rows={[
            ['Height', `${camera.pose.position_m[1].toFixed(1)} m`],
            behind !== null && behind > 0 ? ['Behind the touchline', `${behind.toFixed(0)} m`] : null,
            ['Sees', `${camera.intrinsics.fov_deg[0].toFixed(0)}° across`],
            ['Heights above the grass', { good: 'reliable', usable: 'less certain', poor: 'not reliable' }[camera.quality?.rating ?? 'usable']],
          ]} />
        </Fold>
      ) : null}
    </>
  );
}
