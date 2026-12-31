/** Opens on the result, then shows the app step by step: the picture stays and changes as the text goes by. */
import { useEffect, useRef, useState } from 'react';
import { appShot } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS, WEBSITE } from '../_shared/landing/facts';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { mount } from '../_shared/mount';
import './style.css';

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

const STEPS: readonly { readonly shot: string; readonly name: string; readonly claim: string; readonly does: string; readonly you: string }[] = [
  { shot: 'moment', name: 'Moment', claim: 'Find the frame where the ball is played.', does: 'Finds touches of the ball and lays out the frames around them.', you: 'Pick the frame.' },
  { shot: 'pitch', name: 'Pitch', claim: 'The painted lines say where the camera stood.', does: 'Finds the lines and fits a full-size pitch to them.', you: 'Look whether they match, and drag one that does not.' },
  { shot: 'players', name: 'Players', claim: 'Everyone gets a number and a place on the grass.', does: 'Finds the players, the goalkeeper, the referee and the ball.', you: 'Add anyone it missed.' },
  { shot: 'teams', name: 'Teams', claim: 'Two shirts, one attack.', does: 'Sorts players by their kit and works out who is attacking which goal.', you: 'Swap anyone on the wrong side.' },
  { shot: 'bodies', name: 'Bodies', claim: 'Flat picture in, solid players out.', does: 'Rebuilds every player in 3D in the pose they were in.', you: 'Nothing. Turn it and look around.' },
  { shot: 'offside', name: 'Offside', claim: 'The line, the distance, and how sure it is.', does: 'Measures every attacker to the line, down to the knee or boot that decides it.', you: 'Make your decision, and save it as a one-page report.' },
];

function Walk() {
  const [at, setAt] = useState(0);
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    // The step that crosses the middle of the window is the one shown.
    const seen = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) setAt(Number((e.target as HTMLElement).dataset.i));
    }, { rootMargin: '-50% 0px -50% 0px' });
    for (const li of list.current!.children) seen.observe(li);
    return () => seen.disconnect();
  }, []);
  return (
    <section className="walk" id="how">
      <h2>Six steps, a few minutes</h2>
      <div className="walk__both">
        <div className="walk__stage" aria-hidden="true">
          {STEPS.map((s, i) => <img key={s.shot} src={appShot(s.shot)} alt="" data-on={i === at || undefined} loading="lazy" />)}
        </div>
        <ol ref={list}>
          {STEPS.map((s, i) => (
            <li key={s.shot} data-i={i} data-on={i === at || undefined}>
              <h3><b>{i + 1}</b>{s.name}</h3>
              <p className="walk__claim">{s.claim}</p>
              <img src={appShot(s.shot)} alt={`The ${s.name} step in the app`} loading="lazy" />
              <dl><div><dt>The app</dt><dd>{s.does}</dd></div><div><dt>You</dt><dd>{s.you}</dd></div></dl>
            </li>
          ))}
        </ol>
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
      <section className="hero">
        <h1>One video. One pass. The offside line in 3D.</h1>
        <div className="hero__side">
          <p>Give it an ordinary match video. It shows you who was past the line, by how much, and how sure it is. Free to use.</p>
          <Buttons />
        </div>
        <img src={appShot('matchday')} alt="The result on screen: an attacker 112 cm beyond the offside line, give or take 47 cm, seen in 3D from the side of the pitch" />
      </section>
      <Walk />
      <section className="truth">
        <h2>It tells you when it cannot tell</h2>
        <p>A single camera only shows so much. Every distance comes with a ±, on most calls between 30 and 80 cm. When a player is closer to the line than that, the app says “too close to tell” instead of picking a side.</p>
      </section>
      <section className="ways">
        <h2>Start now</h2>
        <article>
          <h3>In your browser</h3>
          <p>Upload a clip of up to {WEBSITE.clip}. {WEBSITE.perDay}, up to {WEBSITE.size} each, saved in your browser.</p>
          <WebLink className="button button--main">Use the website</WebLink>
        </article>
        <article>
          <h3>On your computer</h3>
          <p>Whole matches, no limit on calls, and your videos never leave the computer. For Windows, fastest with an NVIDIA or Intel graphics card.</p>
          <DownloadLink className="button">Download for Windows</DownloadLink>
        </article>
      </section>
      <section className="questions">
        <h2>Good to know</h2>
        <dl>{QUESTIONS.map(([q, a]) => <div key={q}><dt>{q}</dt><dd>{a}</dd></div>)}</dl>
      </section>
    </main>
    <footer><span>{APP}. Open source, {LICENCE}.</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
