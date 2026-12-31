/**
 * Pictures for the features of the third round. They are drawn from the saved call
 * where that can be done, so they stay sharp and answer to a pointer; the rest is
 * the app's own output. What a page has to set for their colours is in features.css.
 */
import { useState } from 'react';
import { distance, signed } from '../../../src/app/format';
import { Icon } from '../../../src/app/ui/Icon';
import { ball, CHOSEN_FRAME, frames } from '../data';
import { appShot, useCall, useKits } from './calls';
import { Frame, type Crop } from './Frame';
import { Shot } from './parts';
import './features.css';

// --- every body part ---------------------------------------------------------------

/** What the picture shows, seen side on: metres along the pitch and up. */
const SIDE = { left: 8.05, right: 10.85, top: 1.85, bottom: -0.25 };
const across = (x: number) => `${((x - SIDE.left) / (SIDE.right - SIDE.left)) * 100}%`;
const down = (y: number) => `${((SIDE.top - y) / (SIDE.top - SIDE.bottom)) * 100}%`;
const said = (part: string) => part.charAt(0).toUpperCase() + part.slice(1);

/** The attacker side on, with the measured spot of each part, beside the list the app gives. */
export function BodyParts() {
  const call = useCall('beyond');
  const [on, setOn] = useState('left foot');
  const a = call?.attackers[0] ?? null;
  const parts = a?.parts.slice(0, 8) ?? [];
  const line = call?.line.world_x_m ?? 0;
  const far = a?.margin_m ?? 1;
  const shown = parts.find((p) => p.point.part === on) ?? null;
  return (
    <div className="parts">
      <div className="parts__picture"><div>
        <img src={appShot('side')} alt="Player 11 and the second-last defender in 3D, seen side on" loading="lazy" />
        {call !== null ? <i className="parts__line" style={{ left: across(line) }} /> : null}
        {parts.map((p) => <i key={p.point.part} className="parts__dot" data-on={p === shown || undefined} style={{ left: across(p.point.world_m[0]), top: down(p.point.world_m[1]) }} />)}
        {shown !== null ? (
          <span className="parts__reach" style={{ left: across(shown.point.world_m[0]), width: `calc(${across(line)} - ${across(shown.point.world_m[0])})`, top: down(shown.point.world_m[1]) }}><b>{distance(shown.margin_m)}</b></span>
        ) : null}
      </div></div>
      <ul className="parts__list" aria-label="Player 11, distance beyond the line">
        {parts.map((p) => (
          <li key={p.point.part}>
            <button type="button" aria-pressed={p === shown} onPointerEnter={() => setOn(p.point.part)} onFocus={() => setOn(p.point.part)} onClick={() => setOn(p.point.part)}>
              <span>{said(p.point.part)}</span>
              <i><u style={{ left: `${(p.margin_m / far) * 100}%` }} /></i>
              <b>{signed(p.margin_m)}</b>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

// --- the passes --------------------------------------------------------------------

/** The touches the app found in the example video, in seconds, and which is the pass that is looked at. */
const LENGTH = 67;
const TOUCHES = [9.12, 9.64, 9.8, 10.84, 11.24, 11.48, 11.64, 12.36, 12.56, 13.6, 14.3, 17.8, 18.3, 19.1, 19.7, 22.1, 23.7, 24.5, 25.7, 28.2, 28.5, 29.4, 30.9, 32.9, 50.3, 53.3];
const PASS = 30.28;
const AROUND = 4;

/** The whole video with its touches, and the frames around one of them. */
export function PassStrip() {
  const [x, y] = ball.image;
  return (
    <figure className="strip">
      <div className="strip__time" aria-hidden="true">
        <span>0:00</span>
        <div>
          {TOUCHES.map((s) => <i key={s} style={{ left: `${(s / LENGTH) * 100}%` }} />)}
          <i className="strip__now" style={{ left: `${(PASS / LENGTH) * 100}%` }} />
        </div>
        <span>1:07</span>
      </div>
      <ol>
        {frames.filter((f) => Math.abs(f.n - CHOSEN_FRAME) <= AROUND).map((f) => {
          const by = f.n - CHOSEN_FRAME;
          return (
            <li key={f.n} data-pass={by === 0 || undefined}>
              <svg viewBox={`${x - 36} ${y - 58} 70 84`} preserveAspectRatio="xMidYMid slice" role="img" aria-label={by === 0 ? 'The pass: the boot is on the ball' : `${Math.abs(by)} ${Math.abs(by) === 1 ? 'frame' : 'frames'} ${by < 0 ? 'before' : 'after'}`}><image href={f.url} width="1280" height="720" /></svg>
              <span>{by === 0 ? 'Pass' : by < 0 ? `−${-by}` : `+${by}`}</span>
            </li>
          );
        })}
      </ol>
    </figure>
  );
}

const FOUND: readonly { readonly time: string; readonly what: string; readonly sure: string; readonly y: number }[] = [
  { time: '0:09.64', what: 'Touch, body', sure: '95% sure', y: 669 },
  { time: '0:09.80', what: 'Pass, left foot', sure: '100% sure', y: 773 },
  { time: '0:10.84', what: 'Touch, right foot', sure: '85% sure', y: 879 },
  { time: '0:11.24', what: 'Touch, left foot', sure: '97% sure', y: 984 },
];
/** The list the app makes of them. */
export const PassList = () => (
  <div className="passes">
    <p>Passes found<span>32</span></p>
    <ol>
      {FOUND.map((f) => (
        <li key={f.time} data-pass={f.what.startsWith('Pass') || undefined}>
          <Shot name="moment" crop={[27, f.y, 132, 74]} alt="" />
          <b>{f.time}</b><span>{f.what}</span><em>{f.sure}</em>
        </li>
      ))}
    </ol>
  </div>
);

// --- corrections -------------------------------------------------------------------

/** What somebody's part in the attack can be, in the app's own words. */
const PARTS = ['Passer', 'Attacker', 'Defender', 'Not involved'] as const;
const CROP: Crop = [640, 176, 470, 264];

/** A picture of the choices the app gives about a player, one of them open. */
export function Corrections() {
  const call = useCall('beyond');
  const teams = useKits(call);
  const team = call?.teams.looks[call.scene.selection.attack.team ?? 0].name;
  return (
    <div className="choices" role="img" aria-label="Player 11 on the footage, with menus to change their team and their part in the attack, and Undo and Redo">
      {call !== null ? <div className="choices__picture"><Frame call={call} teams={teams} crop={CROP} people="teams" attacker={call.attackers[0].key} /></div> : null}
      <div className="choices__panel" aria-hidden="true">
        <p><b>11</b>Player 11</p>
        <div><span>Team</span><i>{team}<Icon name="down" /></i></div>
        <div data-open><span>Part in this</span><i>Attacker<Icon name="down" /></i></div>
        <ul>{PARTS.map((name) => <li key={name} data-on={name === 'Attacker' || undefined}>{name === 'Attacker' ? <Icon name="check" /> : null}{name}</li>)}</ul>
        <footer><span><Icon name="undo" />Undo</span><span><Icon name="forward" />Redo</span></footer>
      </div>
    </div>
  );
}

// --- something to show ---------------------------------------------------------------

/** The full screen, and the one-page report in front of it. Both came out of the app. */
export const Results = () => (
  <div className="results">
    <div className="results__screen"><Shot name="matchday" crop={[0, 0, 2400, 1402]} alt="Full screen: offside position, 112 cm beyond the line, over the 3D" /></div>
    <img className="results__page" src={appShot('report')} loading="lazy" alt="The one-page report: Offside, 112 cm beyond the line, with the footage, the 3D and the numbers" />
  </div>
);
