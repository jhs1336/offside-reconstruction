import { useState } from 'react';
import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import { steps } from '../_shared/data';
import { Clip, Stepper, Strip, useFrameKeys } from '../_shared/flow/Frames';
import { Icon } from '../_shared/flow/Icon';
import { LayoutSwitch, Panes } from '../_shared/flow/Panes';
import { StaleNote, StepDetails, StepList } from '../_shared/flow/Panels';
import { SceneBars, ViewSelect, type Display } from '../_shared/flow/SceneBars';
import { useFlow, type Flow } from '../_shared/flow/use-flow';
import { Matchday } from '../_shared/matchday/Matchday';
import './style.css';

const GRASS: SceneTheme = {
  sky: '#17181a', ground: '#3d5c3a', mown: '#426340', line: '#e8ebe6', blue: '#3f66d9', gold: '#d3a75a',
  keeper: '#9a9da3', plane: '#ffb224', shadows: true,
};
const PLAIN: SceneTheme = { ...GRASS, ground: '#3a3d42', mown: undefined, line: '#8f959d', blue: '#5b82ff', gold: '#e6b55c' };
const FOOTAGE = { plane: '#ffb224', blue: '#6f93ff', gold: '#f0c274', keeper: '#d0d3d8', pitch: '#4c9dff' };

function Process({ flow }: { readonly flow: Flow }) {
  return (
    <ol className="su-process" aria-label="Steps">
      {steps.map((s, i) => {
        const state = flow.stateOf(i);
        return (
          <li key={s.id} data-state={state}>
            <button
              type="button"
              aria-current={i === flow.at ? 'step' : undefined}
              disabled={state === 'locked' || flow.building !== null}
              title={state === 'locked' ? `Finish ${steps[i - 1].name} first` : state === 'stale' ? 'Out of date' : s.summary}
              onClick={() => flow.go(i)}
            >
              <b>{state === 'done' ? <Icon name="check" size={13} /> : state === 'stale' ? <Icon name="redo" size={13} /> : i + 1}</b>
              {s.name}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function Suite() {
  const flow = useFlow({ arrange: 'stacked', main: 'footage' });
  const [display, setDisplay] = useState<Display>({ line: true, distance: true, grass: true });
  const [wide, setWide] = useState(false);
  const [strip, setStrip] = useState(true);
  const [result, setResult] = useState(false);
  useFrameKeys(flow);
  const theme = display.grass ? GRASS : PLAIN;
  const offside = flow.step === 'offside';
  return (
    <div className="su" data-wide={wide || undefined} data-strip={strip || undefined}>
      <header className="su-top">
        <button type="button" className="su-file" data-later title="All incidents"><Icon name="left" />leicester_60s</button>
        <Process flow={flow} />
        <div className="su-next">
          {flow.last ? (
            <>
              <button type="button" data-later>Export</button>
              <button type="button" className="su-primary" disabled={flow.isStale} onClick={() => setResult(true)}>Matchday view</button>
            </>
          ) : flow.needsBuild ? (
            <button type="button" className="su-primary" disabled={flow.building !== null} onClick={flow.build}>{flow.building !== null ? 'Rebuilding' : 'Rebuild in 3D'}</button>
          ) : (
            <button type="button" className="su-primary" disabled={!flow.canNext} onClick={flow.next}>Continue to {steps[flow.at + 1].name}</button>
          )}
        </div>
      </header>

      <aside className="su-left" aria-label={flow.current.name}><StepList flow={flow} kits={theme} /></aside>

      <main className="su-main">
        <div className="su-tools">
          <LayoutSwitch flow={flow} />
          <span>{flow.building !== null ? 'Rebuilding everyone in 3D' : flow.current.question}</span>
          <button type="button" className="pn-icon" aria-pressed={wide} title={wide ? 'Show the side bars' : 'Hide the side bars'} aria-label="Hide the side bars" onClick={() => setWide(!wide)}><Icon name="expand" /></button>
        </div>
        <div className="su-pictures">
          <Panes
            flow={flow}
            footage={<Footage step={flow.overlay} frame={flow.frame} selected={flow.selected} onSelect={flow.setPerson} person={flow.person} onPerson={flow.setPerson} colours={FOOTAGE} />}
            scene={<Scene3D offside={offside && display.line} theme={theme} view={flow.view} selected={flow.selected} onSelect={flow.setPerson} showDistance={display.distance} person={flow.person} onPerson={offside ? undefined : flow.setPerson} />}
            sceneTools={<ViewSelect flow={flow} />}
            bars={<SceneBars flow={flow} display={display} onDisplay={setDisplay} />}
          />
          <StaleNote flow={flow} />
        </div>
      </main>

      <aside className="su-right" aria-label="Details" data-stale={(flow.isStale && flow.step !== 'bodies') || undefined}><StepDetails flow={flow} kits={theme} /></aside>

      <footer className="su-time" aria-label="Frames">
        <div>
          <Stepper flow={flow} />
          <span>Frame {flow.frame}</span>
          <Clip flow={flow} />
          <button type="button" className="fr-back" onClick={() => setStrip(!strip)}>{strip ? 'Hide frames' : 'Show frames'}</button>
        </div>
        {strip ? <Strip flow={flow} /> : null}
      </footer>
      {result ? <Matchday attacker={flow.selected} onClose={() => setResult(false)} /> : null}
    </div>
  );
}
mount(<Suite />, { ownRow: true });
