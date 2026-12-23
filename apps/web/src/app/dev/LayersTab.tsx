/** What to draw over the app's footage and into its 3D. */
import type { Work } from '../incident/work';
import type { Moment } from '../moment/use-moment';
import { stepIndex } from '../incident/steps';
import { Button, Check, NumberField, Section } from '../ui/controls';
import { m } from './format';
import { LAYERS, type LayerGroup, type LayerId } from './layers';
import { setDev, showLayer, useDev } from './store';
import { Column, Columns, Problem } from './ui';

function Checks({ of }: { readonly of: LayerGroup }) {
  const layers = useDev((s) => s.layers);
  return <>{LAYERS[of].map((l) => <div key={l.id} data-tip={l.tip}><Check label={l.name} on={layers[l.id] === true} onChange={(on) => showLayer(l.id, on)} /></div>)}</>;
}
const any = (layers: Readonly<Partial<Record<LayerId, boolean>>>, group: LayerGroup) => LAYERS[group].some((l) => layers[l.id]);

export function LayersTab({ work, moment }: { readonly work: Work | null; readonly moment: Moment }) {
  const layers = useDev((s) => s.layers);
  const saved = useDev((s) => s.saved);
  const score = useDev((s) => s.score);
  const slid = useDev((s) => s.planeX);
  const video = useDev((s) => s.video);
  const difference = useDev((s) => s.difference);
  const onMoment = work === null || work.step.id === 'moment';
  const scene = work?.scene3d ?? null;
  const line = scene?.offside?.result?.line?.world_x_m ?? null;
  const length = scene?.world.dimensions.length ?? 105;
  const keep = saved.detections?.result.detector.keep_threshold ?? 0.05;
  const all = Object.values(layers).some(Boolean);
  const world = (
    <Section title="In the 3D">
      <Checks of="world" />
      {any(layers, 'world') && work !== null && !work.has3d ? <p className="note">There is no 3D yet. It is there from the Teams step on, once there are bodies.</p> : null}
      {layers.plane3d ? (
        <label className="dev-range">
          <span>The plane</span><output>{m(slid ?? line)}</output>
          <input type="range" min={0} max={length} step={0.01} value={slid ?? line ?? length / 2} aria-label="Where the plane is" onChange={(e) => setDev({ planeX: Number(e.target.value) })} />
        </label>
      ) : null}
      {layers.plane3d && slid !== null && line !== null ? <Button kind="quiet" onClick={() => setDev({ planeX: null })}>Back to the offside line</Button> : null}
      {layers.compare ? (
        <>
          <label className="dev-range">
            <span>How much video</span><output>{Math.round(video * 100)}%</output>
            <input type="range" min={0} max={1} step={0.01} value={video} disabled={difference} aria-label="How much video" onChange={(e) => setDev({ video: Number(e.target.value) })} />
          </label>
          <Check label="Only where they differ" on={difference} onChange={(on) => setDev({ difference: on })} />
          <p className="note">The 3D stays at the recording camera while this is on.</p>
        </>
      ) : null}
    </Section>
  );
  if (work === null) return <Columns><Column><Section title="On this video"><Checks of="frames" /><p className="note">Only the contact evidence is there before an incident is made: pick a pass on the left.</p></Section></Column></Columns>;
  return (
    <Columns>
      <Column>
        <Section title="Pitch" aside={saved.checking ? <span className="note">Working it out</span> : null}>
          <Checks of="pitch" />
          <Problem text={saved.checkError} />
          {onMoment && any(layers, 'pitch') ? <p className="note">These are drawn on the steps after this one.</p> : null}
        </Section>
      </Column>
      <Column>
        <Section title="People and ball">
          <Checks of="people" />
          {layers.boxes || layers.masks || layers.below ? (
            <div className="setting"><span>Least score</span><NumberField label="Least score" unit="" min={keep} max={1} placeholder="measured" value={score} onSet={(v) => setDev({ score: v })} /></div>
          ) : null}
          {onMoment && any(layers, 'people') ? <p className="note">These are drawn on the steps after this one.</p> : null}
        </Section>
      </Column>
      <Column>
        <Section title="On every frame of the video">
          <Checks of="frames" />
          {!onMoment && any(layers, 'frames') ? (
            <>
              <p className="note">These are drawn on the Moment step, where you can go through the frames.</p>
              <div className="actions"><Button onClick={() => work.goTo(stepIndex('moment'))}>Go to Moment</Button></div>
            </>
          ) : null}
          {onMoment && (layers.framePitch || layers.tracks || layers.ballTrack) && saved.tracks && moment.timeline !== null && !saved.tracks.result.frames.some((f) => f.frame_index === moment.frame) ? <p className="note">This frame is outside the seconds that were followed.</p> : null}
        </Section>
      </Column>
      <Column>
        {world}
        {all ? <Section><Button kind="quiet" onClick={() => setDev({ layers: {} })}>Draw none of these</Button></Section> : null}
      </Column>
    </Columns>
  );
}
