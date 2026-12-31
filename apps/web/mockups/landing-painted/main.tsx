/** A headline painted on the grass, readable only from the TV camera; the page then walks away from that camera. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { distance, plusMinus } from '../../src/app/format';
import { appShot, useBodies, useCall } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS, WEBSITE } from '../_shared/landing/facts';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { mount } from '../_shared/mount';
import { Pitch, STOPS } from './Pitch';
import './style.css';

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

/** Without WebGL there is no pitch to paint on: the headline is then plain text. */
const CAN_DRAW = document.createElement('canvas').getContext('webgl2') !== null;

function Walk() {
  const call = useCall('beyond');
  const bodies = useBodies('beyond');
  const root = useRef<HTMLElement>(null);
  const wanted = useRef(0);
  const nudge = useRef<() => void>(() => undefined);
  const [ready, setReady] = useState(false);
  const isReady = useCallback(() => setReady(true), []);
  useEffect(() => {
    const scrolled = () => {
      const el = root.current;
      if (el === null) return;
      // From where the pitch sticks to where it lets go.
      const room = el.firstElementChild!.clientHeight;
      const { top, height } = el.getBoundingClientRect();
      wanted.current = Math.min(STOPS, Math.max(0, ((window.innerHeight - room - top) / Math.max(1, height - room)) * STOPS));
      nudge.current();
    };
    scrolled();
    window.addEventListener('scroll', scrolled, { passive: true });
    window.addEventListener('resize', scrolled);
    return () => { window.removeEventListener('scroll', scrolled); window.removeEventListener('resize', scrolled); };
  }, []);
  const a = call?.attackers[0];
  const camera = call?.scene.world.camera?.position_m;
  const away = a && camera ? Math.round(Math.hypot(camera[0] - a.leading.point.world_m[0], camera[1], camera[2] - a.leading.point.world_m[2])) : 0;
  return (
    <section className="walk" ref={root}>
      <div className="walk__pitch" data-ready={ready || undefined}>
        {call !== null && bodies !== null && CAN_DRAW ? <Pitch call={call} bodies={bodies} wanted={wanted} nudge={nudge} onReady={isReady} /> : null}
        {!ready && CAN_DRAW ? <p className="walk__loading">Rolling out the pitch</p> : null}
      </div>
      <div className="walk__stop">
        <h1 className={CAN_DRAW ? 'unseen' : undefined}>Offside is hard to tell from here</h1>
        <div className="board">
          <div>
            <p>This is what the TV camera sees. {APP} rebuilds the moment in 3D from that one picture, so you can go and look from somewhere better.</p>
            <p className="board__small">Free, with no account. Scroll to walk down there.</p>
          </div>
          <Buttons />
        </div>
      </div>
      <div className="walk__stop">
        <div className="board">
          <h2>The words only worked from up there</h2>
          <p>Adverts on the grass are painted stretched, to look right from one camera. An offside plays the same trick on you. The TV camera is {away} metres away and well off the line, so “level” from there means very little.</p>
        </div>
      </div>
      <div className="walk__stop">
        <div className="board">
          <h2>{a ? distance(a.margin_m) : ''} beyond the line</h2>
          <p>From along the line there is nothing to argue about. The app measures it at the {a?.leading.point.part} and says how far off it could be: {a ? plusMinus(a.uncertainty.range_m) : ''}. When that is more than the gap, it tells you it is too close to tell.</p>
          <p className="board__small">Drag the picture to look around.</p>
        </div>
      </div>
      <div className="walk__stop">
        <div className="board">
          <h2>Take your own match for a walk</h2>
          <p>Any broadcast clip with a few of the pitch’s lines in it will do. It takes a few minutes.</p>
          <Buttons />
        </div>
      </div>
    </section>
  );
}

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <Buttons />
    </header>
    <main id="start">
      <Walk />
      <section className="app">
        <div>
          <h2>What you do, and what it does</h2>
          <p>You choose the moment the ball is played. The app finds the pitch, the players and the teams, rebuilds everyone in 3D and measures the line.</p>
          <p>It shows you every step on the way. Drag a line, swap a shirt or add a player it missed, and it works out the rest again.</p>
          <p>When you have made up your mind, save the picture or a one-page report.</p>
        </div>
        <img src={appShot('bodies')} alt="The app: skeletons drawn over the footage, and the same players in 3D below it" loading="lazy" />
      </section>
      <section className="ways">
        <article>
          <h2>On the website</h2>
          <p>Nothing to install. Upload a clip of up to {WEBSITE.clip} and {WEBSITE.size}, {WEBSITE.perDay}. Your calls are saved in your browser.</p>
          <WebLink className="button button--main">Use the website</WebLink>
        </article>
        <article>
          <h2>On your computer</h2>
          <p>Whole matches and as many calls as you like. Your videos stay with you. Fastest with an NVIDIA or Intel graphics card.</p>
          <DownloadLink className="button">Download for Windows</DownloadLink>
        </article>
      </section>
      <section className="questions">
        <h2>Good questions</h2>
        <dl>{QUESTIONS.map(([q, a]) => <div key={q}><dt>{q}</dt><dd>{a}</dd></div>)}</dl>
      </section>
    </main>
    <footer><span>{APP}</span><span>Open source, {LICENCE}</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
