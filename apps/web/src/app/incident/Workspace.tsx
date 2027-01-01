/** One incident: its steps along the top, the pictures in the middle, a bar of details on each side. */
import { useEffect, useRef, useState } from 'react';
import type { BodyApproach } from '../../bodies/bodies-api';
import { isDemo } from '../../site/demos';
import { DemoNote, SavedNote, SaveProblem, VideoBack } from '../../site/in-workspace';
import { WEBSITE } from '../../site/on';
import { deleteHere, renameHere } from '../../site/saver';
import { updateAnnotations, createIncident } from '../../video/incidents-api';
import { deleteIncident, projectName, renameIncident } from '../../projects/projects-api';
import { clock, fileSize, messageOf, videoName } from '../format';
import { DevSlot } from '../dev/slots';
import { Frames, MomentDetails, MomentList, MomentPicture } from '../moment/Moment';
import { useMoment } from '../moment/use-moment';
import { useFeatures } from '../features';
import { go, type StepId } from '../route';
import { ShowVideo } from '../ShowVideo';
import { Alert, Button, Check, IconButton, Menu, MenuItem, Select, Tips, Working } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { ActivityBar } from './ActivityBar';
import { Asks } from './Asks';
import { BodiesDetails, BodiesList } from './BodiesPanels';
import { footagePicture, saveData, savePicture, saveProject, saveReport } from './export';
import { Flight, FlyButton } from './Flight';
import { Footage } from './Footage';
import { Matchday } from './Matchday';
import { OffsideDetails, OffsideList } from './OffsidePanels';
import { LayoutSwitch, Panes } from './Panes';
import { PlayersDetails, PlayersList, TeamsDetails, TeamsList } from './PeoplePanels';
import { PitchDetails, PitchList } from './PitchPanels';
import { STEPS } from './steps';
import { VIEWS, type View } from './views';
import { LINE_COLOURS, useWork, type WorkProps } from './work';
import { World, type WorldHandle } from './World';

function Process({ work }: WorkProps) {
  return (
    <ol className="process" aria-label="Steps">
      {STEPS.map((s, i) => {
        const state = work.loaded ? work.stateOf(i) : i === work.at ? 'open' : 'locked';
        const look = state === 'done' || state === 'open' ? work.looks[s.id] : undefined;
        return (
          <li key={s.id} data-state={state} data-look={look !== undefined || undefined}>
            <button type="button" aria-label={`${s.name}${look !== undefined ? ', worth a look' : state === 'done' ? ', done' : state === 'stale' ? ', out of date' : ''}`} aria-current={i === work.at ? 'step' : undefined} disabled={state === 'locked'} onClick={() => work.goTo(i)}>
              <b>{state === 'done' ? <Icon name="check" /> : state === 'stale' ? <Icon name="redo" /> : i + 1}</b>
              {s.name}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function ShowMenu({ work }: WorkProps) {
  const { display: d, show, step } = work;
  const offside = step.id === 'offside';
  return (
    <Menu label="What to show" button={<Icon name="show" />}>
      {offside ? (
        <>
          <Check label="Offside plane" on={d.plane} onChange={(plane) => show({ plane })} />
          <Check label="Distance" on={d.distance} onChange={(on) => show({ distance: on })} />
          {d.plane && d.distance ? <Check label="Other attackers’ distances" on={d.others} onChange={(others) => show({ others })} /> : null}
        </>
      ) : null}
      <Check label="Player numbers" on={d.numbers} onChange={(numbers) => show({ numbers })} />
      <Check label="Grass" on={d.grass} onChange={(grass) => show({ grass })} />
      <Check label="Players in kit" on={d.kit} onChange={(kit) => show({ kit })} />
      <Check label="How sure each part is" on={d.unsure} onChange={(unsure) => show({ unsure })} />
      {d.unsure ? <p className="key"><i style={{ background: '#cbd5e1' }} />Sure<i style={{ background: '#fbb315' }} />Less<i style={{ background: '#dc3c3d' }} />Guessed</p> : null}
      {offside ? (
        <div className="swatches" role="group" aria-label="Colour of the line">
          <span>Line colour</span>
          {LINE_COLOURS.map(([name, colour]) => <button key={name} type="button" aria-label={name} data-tip={name} aria-pressed={d.lineColour === colour} style={{ background: colour }} onClick={() => show({ lineColour: colour })} />)}
        </div>
      ) : null}
    </Menu>
  );
}

/** Where the 3D is seen from. It folds to its icons, and remembers that. */
function Views({ work }: WorkProps) {
  const small = work.display.smallViews;
  return (
    <div className="bar views" data-small={small || undefined}>
      <div role="group" aria-label="3D view">
        {VIEWS.map((v, i) => (
          <button key={v.id} type="button" aria-label={v.name} aria-pressed={v.id === work.view.id} data-tip={small ? v.name : undefined} data-keys={String(i + 1)} onClick={() => work.setView(v.id)}>
            <Icon name={v.icon} />{small ? null : v.name}
          </button>
        ))}
      </div>
      <footer>
        <ShowMenu work={work} />
        <FlyButton work={work} />
        <IconButton icon={small ? 'wide' : 'narrow'} label={small ? 'Show the names' : 'Only show the icons'} onClick={() => work.show({ smallViews: !small })} />
      </footer>
    </div>
  );
}

/** One thing at a time that is out of date or could be better, the first step's first: the later ones are made from it. */
function Notice({ work }: WorkProps) {
  const { bodies, building, queued, step, suggestedMoment, improvement } = work;
  const [later, setLater] = useState<string | null>(null);
  const last = ['bodies', 'offside'].includes(step.id);
  if (!work.loaded || step.id === 'moment') return null;
  if (suggestedMoment !== null) {
    return (
      <div className="stale" data-kind="tip" role="status">
        <p>{work.plan?.stages[0].reason} Look at it before you go on.</p>
        <button type="button" onClick={() => work.goTo(0)}>Look at it</button>
        <button type="button" data-kind="quiet" onClick={work.keepMoment}>Mine is right</button>
      </div>
    );
  }
  if (improvement?.id !== 'pitch' && bodies.stale !== null && !building && !queued && last) {
    return (
      <div className="stale" role="status">
        <p>{/calibration/i.test(bodies.stale) ? 'The pitch changed' : 'The people changed'} after the bodies were made, so {step.id === 'bodies' ? 'they are' : 'the answer is'} out of date.</p>
        <button type="button" onClick={() => work.rebuild(bodies.method)}>Rebuild in 3D</button>
      </div>
    );
  }
  if (improvement === null || improvement.text === later || step.id === improvement.id || (!last && improvement.id !== 'pitch')) return null;
  return (
    <div className="stale" data-kind="tip" role="status">
      <p>{work.say(improvement.text)}</p>
      <button type="button" onClick={work.improve}>{improvement.act}</button>
      <button type="button" data-kind="quiet" onClick={() => setLater(improvement.text)}>Not now</button>
    </div>
  );
}

function StepList({ work }: WorkProps) {
  switch (work.step.id) {
    case 'pitch': return <PitchList work={work} />;
    case 'players': return <PlayersList work={work} />;
    case 'teams': return <TeamsList work={work} />;
    case 'bodies': return <BodiesList work={work} />;
    case 'offside': return <OffsideList work={work} />;
    default: return null;
  }
}

/** `onAgain`: open it afresh, after it could not be read. */
export function Workspace({ id, step, onAgain }: { readonly id: string; readonly step: StepId | null; readonly onAgain: () => void }) {
  const work = useWork(id, step);
  const features = useFeatures();
  const { incident, video, display, show, layout, setLayout, shown, tool, setTool } = work;
  const moment = work.step.id === 'moment';
  const [method, setMethod] = useState<BodyApproach | null>(null);
  const approach = method ?? work.bodies.method;
  const [result, setResult] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const world = useRef<WorldHandle | null>(null);

  // --- jobs that need no decision start by themselves -------------------------
  // Finding everyone, then their feet: once for each set of inputs, so that a failure is not tried for ever.
  const tried = useRef(new Set<string>());
  const { at, calibration, detections, job, people } = work;
  const inputs = people.status?.inputs ?? null;
  const todo =
    at < 2 || !calibration || job !== null || people.busy ? null
      : detections === null ? `detect|${calibration.updated_at}`
        : inputs?.placement === 'boxes' ? `feet|${inputs.detections_created_at}|${inputs.detections_corrected_at}|${inputs.calibration_updated_at}` : null;
  const { detect } = work;
  const { findGround } = people;
  useEffect(() => {
    if (todo === null || tried.current.has(todo)) return;
    tried.current.add(todo);
    void (todo.startsWith('detect') ? detect() : findGround());
  }, [todo, detect, findGround]);

  // --- the moment, and starting another incident from it -----------------------
  const chosenFrame = incident?.timing.frame_index ?? null;
  const { ballPoints } = work.follow;
  const m = useMoment({
    video: video.status === 'ready' ? video.video : null,
    timeline: video.timeline,
    start: chosenFrame ?? 0,
    active: moment,
    ballAt: (f) => {
      const p = ballPoints?.find((b) => b.frame_index === f);
      return p ? [p.x, p.y] : null;
    },
  });
  const [starting, setStarting] = useState(false);
  const takeFrame = async () => {
    if (m.timeline === null || m.videoId === null) return;
    setStarting(true);
    setError(null);
    try {
      const near = work.plan?.suggested_moment ?? null;
      const from = m.suggested !== null ? { scan_id: m.suggested.scanId, touch_id: m.suggested.touch.id }
        : near !== null && near.frame_index === m.frame ? { scan_id: near.scan_id, touch_id: near.touch_id } : null;
      const made = await createIncident(m.videoId, m.timeline.pts[m.frame], { note: '', points: [] }, from);
      go({ screen: 'incident', id: made.id, step: 'pitch' });
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setStarting(false);
    }
  };
  // The note is saved a moment after typing stops. Points marked elsewhere are sent back as they were.
  const noteTimer = useRef(0);
  const saveNote = (note: string) => {
    clearTimeout(noteTimer.current);
    noteTimer.current = window.setTimeout(() => {
      const points = (incident?.annotations.points ?? []).map(({ label, x, y }) => ({ label, x, y }));
      updateAnnotations(id, { note, points }).then(() => setError(null), (err: unknown) => setError(messageOf(err)));
    }, 600);
  };

  // --- keys -----------------------------------------------------------------
  const { setView, asking, setAsking } = work;
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as Element).closest?.('input, select, textarea') || e.ctrlKey || e.metaKey || e.altKey) return;
      // One thing at a time: the tool in hand first, then what is open over the pictures, then back out of what the 3D is closer to.
      if (e.key === 'Escape' && tool !== null) setTool(null);
      else if (e.key === 'Escape' && asking && !result) setAsking(false);
      else if (e.key === 'Escape' && shown !== 'footage' && !result) world.current?.back();
      const v = VIEWS[Number(e.key) - 1];
      if (v && shown !== 'footage') setView(v.id);
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [shown, tool, asking, result, setTool, setAsking, setView]);

  // --- what the project is called ---------------------------------------------
  const [called, setCalled] = useState<string | null>(null);
  /** The new name being typed (null: it is not being renamed). */
  const [naming, setNaming] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    projectName(id, controller.signal).then((name) => setCalled((now) => now ?? name), () => undefined); // renamed meanwhile: that counts
    return () => controller.abort();
  }, [id]);
  const plain = incident ? videoName(incident.video.file_name) : '';
  const name = called ?? plain;
  const rename = () => {
    if (naming === null) return;
    setNaming(null);
    if (naming.trim() === (called ?? '')) return;
    (WEBSITE ? renameHere(id, naming) : renameIncident(id, naming)).then((now) => {
      setCalled(now);
      setError(null);
    }, (err: unknown) => setError(messageOf(err)));
  };
  const time = incident ? clock(incident.timing.time_s) : '';
  useEffect(() => {
    document.title = name ? `${name} ${time}, ${__APP_NAME__}` : __APP_NAME__;
    return () => void (document.title = __APP_NAME__);
  }, [name, time]);

  const file = `${name} ${time}`.replace(/[<>:"/\\|?*]/g, '-');
  const saving = (request: () => Promise<unknown>) => () => {
    setError(null);
    request().catch((err: unknown) => setError(messageOf(err)));
  };
  const saveFootage = saving(async () => savePicture(await footagePicture(work), file));
  const save3d = saving(async () => {
    const picture = world.current?.picture() ?? null;
    if (picture === null) throw new Error('Show the 3D first.');
    await savePicture(picture, `${file} 3D`);
  });

  /** The 3D for the report, brought on screen for a moment when only the footage is there. */
  const scenePicture = async (): Promise<HTMLCanvasElement | null> => {
    if (!work.has3d) return null;
    const { show: before } = layout;
    const away = shown === 'footage';
    if (away) setLayout({ show: 'both' });
    try {
      if (away) {
        for (let tries = 0; tries < 50 && world.current === null; tries++) await new Promise((r) => setTimeout(r, 100));
        // The players are dressed and the view is reached.
        await new Promise((r) => setTimeout(r, 1500));
      }
      return world.current?.picture() ?? null;
    } finally {
      if (away) setLayout({ show: before });
    }
  };
  const report = async (about: string) => saveReport(work, about, await scenePicture(), file);
  const [deleting, setDeleting] = useState(false);
  const remove = saving(async () => {
    setDeleting(false);
    await (WEBSITE ? deleteHere(id) : deleteIncident(id));
    go({ screen: 'library' });
  });

  const small = shown === 'both' && layout.arrange === 'window' && layout.main === '3d';
  const footage = moment && video.status === 'ready' ? <MomentPicture moment={m} small={small} /> : <Footage work={work} small={small} />;
  const { scene3d } = work;
  const demo = isDemo(id);
  /** The backend does not have the video: a demo has none, and on the website it is sent again. */
  const noVideo = video.status === 'unavailable' || video.status === 'error';
  const videoBack = WEBSITE && !demo && video.status === 'unavailable' && incident !== null && (moment || (work.loaded && work.bodies.current.length === 0))
    ? <VideoBack incident={incident} wanted={work.loaded && work.bodies.current.length === 0} onBack={() => void video.open(id)} /> : null;
  const offsideStep = work.step.id === 'offside';
  const view3d = work.has3d && scene3d !== null ? (
    <World
      ref={world}
      scene={scene3d}
      meshes={work.meshes}
      teams={work.teams}
      view={work.view.id}
      turn={work.view.turn}
      line={offsideStep && !work.heldBack ? work.line3d : null}
      attacker={offsideStep ? work.attacker : null}
      others={offsideStep ? work.others : undefined}
      current={work.current}
      hover={work.hover}
      display={display}
      onPick={work.pick}
      onHover={work.setHover}
    />
  ) : null;

  return (
    <div className="app" data-demo={demo || undefined} data-left={display.left || undefined} data-right={display.right || undefined} style={{ '--accent': display.lineColour } as React.CSSProperties}>
      <header className="top">
        <div className="file">
          <IconButton icon="back" label="All incidents" onClick={() => go({ screen: 'library' })} />
          {naming === null ? <h1>{name}</h1> : (
            <input
              className="name" aria-label="Name of the project" autoFocus maxLength={200} spellCheck={false} placeholder={plain} value={naming}
              onFocus={(e) => e.target.select()} onChange={(e) => setNaming(e.target.value)} onBlur={rename}
              onKeyDown={(e) => {
                if (e.key === 'Enter') e.currentTarget.blur();
                else if (e.key === 'Escape') setNaming(null);
              }}
            />
          )}
          <span>{time}</span>
          <SavedNote id={id} />
          {incident !== null && !demo ? (
            <Menu label="Project" side="below" button={<Icon name="down" />}>
              <MenuItem onClick={() => setNaming(name)}>Rename</MenuItem>
              <MenuItem onClick={saving(() => saveProject(work, false, file))}>Export project</MenuItem>
              <MenuItem disabled={video.status !== 'ready'} onClick={saving(() => saveProject(work, true, file))}>Export with video ({fileSize(incident.video.size_bytes)})</MenuItem>
              <MenuItem onClick={() => setDeleting(true)}>Delete project</MenuItem>
              <p className="note">An export is one file, to keep or to open on another computer.</p>
            </Menu>
          ) : null}
        </div>
        <Process work={work} />
        <Next work={work} approach={approach} onExport={{ footage: saveFootage, scene: save3d, data: saving(() => saveData(work, file)) }} onResult={() => setResult(true)} />
      </header>
      {demo ? <DemoNote /> : null}

      <aside className="side side--left" aria-label={work.step.name}>
        <div className="ask"><h2>{work.step.name}</h2><p>{work.step.question}</p></div>
        {work.error !== null ? <section className="section"><Alert tone="bad" title="The incident could not be read"><p>{work.error}</p><Button onClick={onAgain}>Try again</Button></Alert></section>
          : moment ? (noVideo ? null : <MomentList moment={m} />) : <StepList work={work} />}
        {videoBack}
        <ActivityBar work={work} />
      </aside>

      <main className="main">
        <div className="tools">
          <IconButton icon="left" label={display.left ? 'Hide the left bar' : 'Show the left bar'} on={display.left} onClick={() => show({ left: !display.left })} />
          <LayoutSwitch layout={layout} onLayout={setLayout} shown={shown} ready={work.has3d} />
          <div>
            <Asks work={work} goToFrame={video.status === 'ready' ? m.goTo : undefined} />
            <IconButton icon="right" label={display.right ? 'Hide the right bar' : 'Show the right bar'} on={display.right} onClick={() => show({ right: !display.right })} />
          </div>
        </div>
        <div className="pictures">
          <Panes
            layout={layout}
            onLayout={setLayout}
            shown={shown}
            footage={footage}
            scene={view3d}
            sceneTools={
              <>
                <Select kind="view" label="3D view" value={work.view.id} onChange={(v) => work.setView(v as View)} options={VIEWS.map((v) => [v.id, v.name] as const)} />
                <ShowMenu work={work} />
                <FlyButton work={work} />
              </>
            }
            bars={<Views work={work} />}
          />
          {work.flight !== null ? <Flight key={work.flight.kind} work={work} world={world} /> : null}
          <Notice work={work} />
          <SaveProblem onExport={saving(() => saveProject(work, false, file))} />
          {work.unsaved !== null ? <div className="stale" role="alert"><p>Your last names or steps are not saved yet: {work.unsaved} Trying again.</p></div> : null}
          {deleting ? (
            <div className="stale" role="alertdialog" aria-label="Delete project">
              <p>Delete {name}? {WEBSITE ? 'It is deleted from this browser, and cannot be put back.' : 'It goes to Recently deleted, from where you can put it back. The video stays.'}</p>
              <button type="button" onClick={remove}>Delete</button>
              <button type="button" data-kind="quiet" onClick={() => setDeleting(false)}>Keep it</button>
            </div>
          ) : null}
          {error !== null ? <div className="stale" role="alert"><p>{error}</p><button type="button" onClick={() => setError(null)}>Close</button></div> : null}
        </div>
        {moment ? <Frames moment={m} chosenFrame={chosenFrame} /> : null}
      </main>

      <aside className="side side--right" aria-label="Details" data-old={(work.bodies.stale !== null && offsideStep) || undefined} data-busy={(offsideStep && (work.people.busy || work.scene.busy)) || undefined} aria-busy={offsideStep && work.scene.busy} data-tool={tool?.id}>
        {!work.loaded && work.error === null && !moment ? <section className="section"><Working label="Opening" /></section> : null}
        {moment && incident !== null ? (
          video.status === 'ready' ? (
            <MomentDetails moment={m} chosenFrame={chosenFrame} note={incident.annotations.note} onNote={saveNote} onUse={() => void takeFrame()} busy={starting}>
              {video.verification?.status === 'mismatch' ? <Alert title="The video file has changed"><p>{video.verification.messages.join(' ')} The saved frame is still used.</p></Alert> : null}
            </MomentDetails>
          ) : (
            <section className="section">
              {demo && noVideo ? <p className="note">{video.error}</p>
                : videoBack !== null ? <p className="note">The server does not have the video of this incident yet.</p>
                  : noVideo ? <Alert title="The video cannot be opened"><p>{video.error} The saved frame still works for every other step.</p>{features?.choose_files && video.status === 'unavailable' ? <ShowVideo incident={id} onFound={() => void video.open(id)} /> : null}</Alert> : <Working label="Opening the video" />}
            </section>
          )
        ) : null}
        {work.loaded ? (
          <>
            {work.step.id === 'pitch' ? <PitchDetails work={work} /> : null}
            {work.step.id === 'players' ? <PlayersDetails work={work} /> : null}
            {work.step.id === 'teams' ? <TeamsDetails work={work} /> : null}
            {work.step.id === 'bodies' ? <BodiesDetails work={work} method={approach} onMethod={setMethod} /> : null}
            {work.step.id === 'offside' ? <OffsideDetails work={work} onReport={report} /> : null}
          </>
        ) : null}
      </aside>
      <Tips />
      {result && scene3d !== null && work.attacker !== null ? <Matchday work={work} onClose={() => setResult(false)} /> : null}
      {__DEV_TOOLS__ ? <DevSlot name="incident" work={work} moment={m} /> : null}
    </div>
  );
}
/** The one button that goes on, and in the last step what can be done with the answer. */
function Next({ work, approach, onExport, onResult }: WorkProps & {
  readonly approach: BodyApproach;
  readonly onExport: { readonly footage: () => void; readonly scene: () => void; readonly data: () => void };
  readonly onResult: () => void;
}) {
  const { step, pitch, progress, bodies, building, queued, job, people } = work;
  if (!work.loaded) return <div className="next" />;
  const on = STEPS[work.at + 1];
  const main = (text: string, disabled: boolean, act: () => void, tip?: string) => (
    <div className="next"><Button kind="main" disabled={disabled} tip={tip} onClick={act}>{text}</Button></div>
  );
  switch (step.id) {
    case 'pitch':
      return main(
        pitch.saving ? 'Saving' : `Continue to ${on.name}`,
        !pitch.canSave || pitch.unnamed,
        () => void (async () => {
          if (!pitch.unsaved || (await pitch.save())) work.goOn();
        })(),
        pitch.unnamed ? 'Say which line each drawing follows first' : undefined,
      );
    case 'players':
      return main(`Continue to ${on.name}`, !progress.detected || job !== null || people.busy, work.goOn);
    case 'teams':
      return main(`Continue to ${on.name}`, !progress.attack || people.busy, work.goOn, progress.attack ? undefined : 'Choose who attacks, and which way');
    case 'bodies':
      if (work.noBodies !== null) return main('Continue without bodies', people.busy, work.goWithoutBodies);
      return !progress.bodies || building || queued
        ? main(building ? 'Rebuilding' : queued ? 'Rebuilding is next' : 'Rebuild in 3D', building || queued, () => work.rebuild(approach), queued ? 'Starts when the play has been followed' : undefined)
        : main(`Continue to ${on.name}`, bodies.stale !== null, work.goOn, bodies.stale !== null ? 'Rebuild the bodies first' : undefined);
    case 'offside':
      return (
        <div className="next">
          <Menu label="Export" plain side="below" button="Export">
            <MenuItem onClick={onExport.footage}>Footage as a picture</MenuItem>
            <MenuItem disabled={work.shown === 'footage'} onClick={onExport.scene}>3D as a picture</MenuItem>
            <MenuItem onClick={onExport.data}>Everything as data (JSON)</MenuItem>
          </Menu>
          <Button kind="main" disabled={work.attacker === null || bodies.stale !== null || work.scene.busy} onClick={onResult}>Matchday view</Button>
        </div>
      );
    default:
      return main(`Continue to ${on.name}`, false, work.goOn);
  }
}
