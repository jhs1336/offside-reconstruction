import { FOOTBALL_STANDARDS, LENGTH_RANGE, WIDTH_RANGE, type FootballStandard } from '../../calibration/field-settings-api';
import { Alert, Button, Facts, Fold, IconButton, NumberField, Section, Segments, Select, Setting, Working } from '../ui/controls';
import { FromAbove } from './parts';
import { stageIn } from './plan';
import type { WorkProps } from './work';

/** Further than this off a painted line (px in a frame 1280 wide) can be seen, and is worth a look. */
const FAR_OFF = 6;

export function PitchList({ work }: WorkProps) {
  const { pitch, lit, setLit } = work;
  const name = new Map(pitch.markings.map((m) => [m.id, m.name]));
  const found = (pitch.fit?.found ?? []).filter((f) => name.has(f.id));
  const light = (id: string) => ({ onPointerEnter: () => setLit(id), onPointerLeave: () => setLit(null), onFocus: () => setLit(id), onBlur: () => setLit(null) });
  return (
    <>
      <Section title={pitch.mode === 'automatic' ? 'Lines found' : 'Lines it fits'} aside={found.length ? <span className="count">{found.length}</span> : null}>
        {pitch.pending && pitch.fit === null ? <Working label={pitch.mode === 'automatic' ? 'Finding the pitch lines' : 'Fitting what you drew'} usual={pitch.mode === 'automatic' ? 'The first time takes longer' : undefined} /> : null}
        {found.length ? (
          <ul className="rows">
            {found.map((f) => (
              <li key={f.id}>
                <button type="button" className="row" data-hover={lit === f.id || undefined} {...light(f.id)}>
                  <span>{name.get(f.id)}</span>
                  <small>{f.px === null ? '' : f.px > FAR_OFF * (work.width / 1280) ? <em>{f.px.toFixed(1)} px</em> : `${f.px.toFixed(1)} px`}</small>
                </button>
              </li>
            ))}
          </ul>
        ) : !pitch.pending ? <p className="note">{pitch.mode === 'manual' ? 'Draw along at least four painted lines, in both directions, or mark corners where lines meet.' : 'None.'}</p> : null}
      </Section>
      <Section title="Drawn by you" aside={pitch.drawn.length ? <IconButton icon="remove" label="Remove everything you drew" onClick={pitch.clear} /> : null}>
        {pitch.drawn.length === 0 ? (
          <p className="note">{pitch.mode === 'automatic' ? 'Nothing. If a found line is off, draw along the painted one and the pitch follows it.' : 'Nothing yet.'}</p>
        ) : (
          <ul className="drawn">
            {pitch.drawn.map((d) => {
              const choices = pitch.choices[d.kind];
              return (
                <li key={d.n} data-picked={d.n === pitch.picked || undefined} data-missed={(d.is !== null && pitch.fit?.missed.has(d.is)) || undefined} onPointerEnter={() => pitch.pick(d.n)}>
                  <Select label={d.kind === 'line' ? 'Which line this is' : 'Which corner this is'} value={d.is ?? ''} onChange={(id) => pitch.name(d.n, id)} options={d.is === null ? [['', d.kind === 'line' ? 'Which line is this?' : 'Which corner is this?'], ...choices] : choices} />
                  <IconButton icon="remove" label="Remove it" onClick={() => pitch.remove(d.n)} />
                  {d.is !== null && pitch.fit?.missed.has(d.is) ? <p className="note"><em>The rest does not agree with this one.</em></p> : null}
                </li>
              );
            })}
          </ul>
        )}
      </Section>
    </>
  );
}

export function PitchDetails({ work }: WorkProps) {
  const { pitch, tool, setTool, follow } = work;
  const { settings, fit } = pitch;
  const saved = stageIn(work.plan, 'pitch');
  const around = pitch.lookingAround ? <Working label="Following the camera" usual="Usually about a minute" value={follow.running?.progress?.value} max={follow.running?.progress?.max} /> : null;
  const camera = fit?.camera?.pose ? fit.camera : null;
  const behind = camera?.pose && fit ? (work.side > 0 ? camera.pose.position_m[2] - fit.dimensions.width : -camera.pose.position_m[2]) : null;
  return (
    <>
      <Section>
        {around !== null ? (
          <Alert title="Not sure enough yet">
            <p>This frame alone leaves some doubt, so the frames around it are being looked at too.</p>
            {around}
          </Alert>
        ) : pitch.failed ? (
          <Alert tone="bad" title="No pitch was found">
            <p>Too few painted lines were recognised in this frame.</p>
            <Button onClick={() => pitch.setMode('manual')}>Draw the lines by hand</Button>
          </Alert>
        ) : pitch.error ? (
          <Alert tone="bad" title="That did not work"><p>{pitch.error}</p></Alert>
        ) : fit ? (
          <Alert tone={fit.verdict.tone} title={fit.verdict.title}><p>{fit.verdict.text}</p></Alert>
        ) : <p className="note">{pitch.pending && pitch.mode === 'automatic' ? 'Looking for the painted lines.' : (pitch.byHandOnly ?? 'Draw along the painted lines you can see.')}</p>}
        {!pitch.unsaved && !pitch.pending && work.looks.pitch && saved?.reason ? (
          <Alert title="This can be better">
            <p>{saved.reason}</p>
            <Button onClick={pitch.fitAgain}>Fit it again</Button>
          </Alert>
        ) : null}
        {pitch.unnamed ? <p className="note"><em>Say which line each drawing follows, in the list or by clicking it on the map.</em></p> : null}
        {pitch.revert ? <div className="actions"><Button kind="quiet" onClick={pitch.revert}>Back to the saved one</Button></div> : null}
      </Section>
      <FromAbove work={work} />
      <Section title="This pitch">
        <div className="setting">
          <span>Lines</span>
          <Segments label="How the lines are found" value={pitch.mode} disabled={pitch.byHandOnly !== null} options={[['automatic', 'Found'], ['manual', 'By hand']]} onChange={pitch.setMode} />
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
        {fit ? <p className="note">{fit.size}. Fill it in only if you know it.</p> : null}
        <div className="setting">
          <span>Line colour</span>
          <span className="colours">
            {settings.colours.map((c) => <button key={c} type="button" aria-label={`Stop using ${c}`} data-tip="Remove" style={{ background: c }} onClick={() => settings.setColours(settings.colours.filter((x) => x !== c))} />)}
            {settings.colours.length === 0 ? <span>Any</span> : null}
            <IconButton icon="picker" label="Only use lines of one colour: pick it from the frame" on={tool?.id === 'colour'} disabled={settings.full || settings.busy} onClick={() => setTool(tool?.id === 'colour' ? null : { id: 'colour' })} />
          </span>
        </div>
        {settings.sampled ? <p className="note"><em>{settings.sampled}</em></p> : null}
        {pitch.mode === 'automatic' && fit ? <Button kind="quiet" onClick={pitch.swapEnds}>The goals are the wrong way round</Button> : null}
      </Section>
      {camera?.pose && camera.intrinsics ? (
        <Fold title="Camera">
          <Facts rows={[
            ['Height', `${camera.pose.position_m[1].toFixed(1)} m`],
            behind !== null && behind > 0 ? ['Behind the touchline', `${behind.toFixed(0)} m`] : null,
            ['Sees', `${camera.intrinsics.fov_deg[0].toFixed(0)}° across`],
            ['Heights above the grass', { good: 'reliable', usable: 'less certain', poor: 'not reliable' }[camera.quality?.rating ?? 'usable']],
          ]} />
          {(fit?.warnings ?? []).map((w) => <p key={w} className="note">{w}</p>)}
        </Fold>
      ) : null}
    </>
  );
}
