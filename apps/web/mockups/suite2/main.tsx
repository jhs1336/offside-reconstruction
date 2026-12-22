import { useCallback, useEffect, useRef, useState } from 'react';
import { mount } from '../_shared/mount';
import { frameTime, CHOSEN_FRAME, steps, VIEWS } from '../_shared/data';
import { StaleNote } from '../_shared/flow/Panels';
import { LayoutSwitch, Panes } from '../_shared/flow/Panes';
import { useFrameKeys } from '../_shared/flow/Frames';
import { useFlow, type Flow } from '../_shared/flow/use-flow';
import { Matchday } from '../_shared/matchday/Matchday';
import { Check, Icon, IconButton, Menu, Tips, VIEW_ICON } from './controls';
import { Frames } from './Frames';
import { StepDetails, StepList } from './Panels';
import { Picture } from './Picture';
import { LINE_COLOURS, useKitColours, useUi, type Ui } from './use-ui';
import { World } from './World';
import './style.css';

function Process({ flow }: { readonly flow: Flow }) {
  return (
    <ol className="s2-process" aria-label="Steps">
      {steps.map((s, i) => {
        const state = flow.stateOf(i);
        return (
          <li key={s.id} data-state={state}>
            <button
              type="button"
              aria-current={i === flow.at ? 'step' : undefined}
              disabled={state === 'locked' || flow.building !== null}
              data-tip={state === 'locked' ? `Finish ${steps[i - 1].name} first` : state === 'stale' ? 'Out of date' : state === 'done' ? s.summary.replace('Attacker A', 'Player 10') : s.question}
              onClick={() => flow.go(i)}
            >
              <b>{state === 'done' ? <Icon name="check" /> : state === 'stale' ? <Icon name="redo" /> : i + 1}</b>
              {s.name}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function ShowMenu({ flow, ui }: { readonly flow: Flow; readonly ui: Ui }) {
  const { display: d, show } = ui;
  return (
    <Menu label="What to show" button={<Icon name="show" />}>
      {flow.step === 'offside' ? (
        <>
          <Check label="Offside plane" on={d.plane} onChange={(plane) => show({ plane })} />
          <Check label="Distance" on={d.distance} onChange={(on) => show({ distance: on })} />
        </>
      ) : null}
      <Check label="Player numbers" on={d.numbers} onChange={(numbers) => show({ numbers })} />
      <Check label="Grass" on={d.grass} onChange={(grass) => show({ grass })} />
      {flow.step === 'offside' ? (
        <div className="s2-swatches" role="group" aria-label="Colour of the line">
          <span>Line colour</span>
          {LINE_COLOURS.map(([name, colour]) => <button key={name} type="button" aria-label={name} data-tip={name} aria-pressed={d.lineColour === colour} style={{ background: colour }} onClick={() => show({ lineColour: colour })} />)}
        </div>
      ) : null}
    </Menu>
  );
}

/** Where the 3D is seen from. It folds to its icons, and remembers that. */
function Views({ flow, ui }: { readonly flow: Flow; readonly ui: Ui }) {
  const small = ui.display.smallViews;
  return (
    <div className="s2-bar s2-views" data-small={small || undefined}>
      <div role="group" aria-label="3D view">
        {VIEWS.map((v, i) => (
          <button key={v.id} type="button" aria-label={v.name} aria-pressed={v.id === flow.view} data-tip={small ? v.name : undefined} data-keys={String(i + 1)} onClick={() => flow.setView(v.id)}>
            <Icon name={VIEW_ICON[v.id]} />{small ? null : v.name}
          </button>
        ))}
      </div>
      <footer>
        <ShowMenu flow={flow} ui={ui} />
        <IconButton icon={small ? 'wide' : 'narrow'} label={small ? 'Show the names' : 'Only show the icons'} onClick={() => ui.show({ smallViews: !small })} />
      </footer>
    </div>
  );
}

const typing = (e: KeyboardEvent) => (e.target as Element).closest?.('input, select') != null;

function Suite2() {
  const flow = useFlow({ arrange: 'stacked', main: 'footage' });
  const ui = useUi(flow);
  const kits = useKitColours(flow);
  const [result, setResult] = useState(false);
  const { display, show } = ui;
  const offside = flow.step === 'offside';
  const { setView, layout, shown } = flow;
  useFrameKeys(flow);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (typing(e)) return;
      if (e.key === 'Escape') ui.setTool(null);
      const v = VIEWS[Number(e.key) - 1];
      if (v && shown !== 'footage') setView(v.id);
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  });
  // The 3D redraws only when something in it changes, so its handlers must stay the same.
  const latest = useRef(flow.setPerson);
  useEffect(() => {
    latest.current = flow.setPerson;
  });
  const pick = useCallback((key: string) => latest.current(key), []);
  const { setHover } = ui;
  const inWindow = shown === 'both' && layout.arrange === 'window' && layout.main === '3d';
  const picture = <Picture flow={flow} ui={ui} kits={kits} small={inWindow} />;
  return (
    <div className="s2" data-left={display.left || undefined} data-right={display.right || undefined} style={{ '--accent': display.lineColour } as React.CSSProperties}>
      <header className="s2-top">
        <div className="s2-file">
          <IconButton icon="back" label="All incidents" later />
          <h1>Leicester v Arsenal</h1>
          <span>{frameTime(CHOSEN_FRAME)}</span>
        </div>
        <Process flow={flow} />
        <div className="s2-next">
          {flow.last ? (
            <>
              <button type="button" className="s2-button s2-button--quiet" data-later>Export</button>
              <button type="button" className="s2-button s2-button--main" disabled={flow.isStale || flow.building !== null} onClick={() => setResult(true)}>Matchday view</button>
            </>
          ) : flow.needsBuild ? (
            <button type="button" className="s2-button s2-button--main" disabled={flow.building !== null} onClick={flow.build}>{flow.building !== null ? 'Rebuilding' : 'Rebuild in 3D'}</button>
          ) : (
            <button type="button" className="s2-button s2-button--main" disabled={!flow.canNext} onClick={flow.next}>Continue to {steps[flow.at + 1].name}</button>
          )}
        </div>
      </header>

      <aside className="s2-side s2-left" aria-label={flow.current.name}>
        <div className="s2-ask"><h2>{flow.current.name}</h2><p>{flow.current.question}</p></div>
        <StepList flow={flow} ui={ui} kits={kits} />
      </aside>

      <main className="s2-main">
        <div className="s2-tools">
          <IconButton icon="left" label={display.left ? 'Hide the left bar' : 'Show the left bar'} on={display.left} onClick={() => show({ left: !display.left })} />
          <LayoutSwitch flow={flow} />
          <IconButton icon="right" label={display.right ? 'Hide the right bar' : 'Show the right bar'} on={display.right} onClick={() => show({ right: !display.right })} />
        </div>
        <div className="s2-pictures">
          <Panes
            flow={flow}
            footage={picture}
            scene={<World view={flow.view} selected={flow.selected} current={ui.current} hover={ui.hover} offside={offside} display={display} onPick={pick} onHover={setHover} />}
            sceneTools={
              <>
                <span className="s2-select s2-select--view">
                  <select aria-label="3D view" value={flow.view} onChange={(e) => flow.setView(e.target.value as typeof flow.view)}>{VIEWS.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</select>
                  <Icon name="down" />
                </span>
                <ShowMenu flow={flow} ui={ui} />
              </>
            }
            bars={<Views flow={flow} ui={ui} />}
          />
          <StaleNote flow={flow} />
        </div>
        {flow.step === 'moment' ? <Frames flow={flow} /> : null}
      </main>

      <aside className="s2-side s2-right" aria-label="Details" data-old={(flow.isStale && flow.step !== 'bodies') || undefined}>
        <StepDetails flow={flow} ui={ui} kits={kits} />
      </aside>
      <Tips />
      {result ? <Matchday attacker={flow.selected} onClose={() => setResult(false)} wholePlane nameOf={ui.nameOf} /> : null}
    </div>
  );
}
mount(<Suite2 />, { ownRow: true });
