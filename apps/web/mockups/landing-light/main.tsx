/** White and calm: the guided call, then the app's own viewer, and one large picture for each feature. */
import { useRef, type ReactNode } from 'react';
import { APP, HOW, LICENCE, QUESTIONS } from '../_shared/landing/facts';
import { BodyParts, Corrections, PassStrip, Results } from '../_shared/landing/features';
import { Guide, type GuideHandle, type Look } from '../_shared/landing/Guide';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Compare } from '../_shared/landing/parts';
import { mount } from '../_shared/mount';
import './style.css';

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

const VIEWER: readonly { readonly name: string; readonly text: string; readonly show: string; readonly look: Partial<Look> }[] = [
  { name: 'Does the 3D match?', text: 'See for yourself: slide between the video and the 3D made from it.', show: 'Slide between the two', look: { shown: 'footage', slide: true } },
  { name: 'Any angle you like', text: 'Along the offside line, side on, from above, or from the TV camera.', show: 'Look along the line', look: { view: 'line' } },
  { name: 'Honest about close ones', text: 'Every distance has a ±. If the gap is smaller, it is too close to tell.', show: 'See a close call', look: { id: 'close' } },
];
const FEATURES: readonly { readonly name: string; readonly text: string; readonly picture: ReactNode }[] = [
  { name: 'Every body part measured', text: 'Head, shoulders, body, legs and feet each have their own distance to the line, and the one furthest forward decides. Hands and arms never count.', picture: <BodyParts /> },
  { name: 'Finds the pass for you', text: 'It searches the video for touches of the ball and lays out the frames around each one, so that you can stop at the right moment.', picture: <PassStrip /> },
  { name: 'Every step can be corrected', text: 'The app does the work, and you have the last word: move a pitch line, change a team, add a player. Undo it, redo it, or go back to an earlier answer.', picture: <Corrections /> },
  { name: 'Something to show', text: 'Put the result on a full screen, save it as a picture, or keep a one-page PDF with the footage, the 3D and your decision.', picture: <Results /> },
];

function Page() {
  const guide = useRef<GuideHandle>(null);
  return (
    <>
      <header className="top">
        <a className="top__name" href="#start">{APP}</a>
        <nav aria-label="Page"><a href="#how">How it works</a><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
        <Buttons />
      </header>
      <main id="start">
        <section className="hero">
          <h1>Was it offside? Check it yourself.</h1>
          <p>{APP} turns a video of a match into a 3D scene and measures how far each attacker is from the line. It is free. Try it on a real call, in four short steps.</p>
        </section>
        <Guide ref={guide} zoom="whole" bar="edge" />
        <ul className="viewer">
          {VIEWER.map((v) => <li key={v.name}><h2>{v.name}</h2><p>{v.text}</p><button type="button" className="button" onClick={() => guide.current?.open(v.look)}>{v.show}</button></li>)}
        </ul>

        <section className="how" id="how">
          <h2>How it works</h2>
          <p>The same four steps on your own video, in a few minutes. The app does the work and you check it.</p>
          <ol>{HOW.map(([name, app, you], i) => <li key={name}><h3><b>{i + 1}</b>{name}</h3><p>{app}</p><p><strong>You</strong> {you.charAt(0).toLowerCase() + you.slice(1)}</p></li>)}</ol>
        </section>

        <section className="features" id="features">
          <h2>Features</h2>
          {FEATURES.map((f) => <article key={f.name}><div><h3>{f.name}</h3><p>{f.text}</p></div>{f.picture}</article>)}
        </section>

        <section className="compare" id="compare">
          <h2>Website or download?</h2>
          <p>The same app, free both ways. Start with the website, and take the download when you want whole matches.</p>
          <Compare />
        </section>

        <section className="questions" id="questions">
          <h2>Common questions</h2>
          <div>{QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
        </section>

        <section className="last">
          <h2>Got a call you still argue about?</h2>
          <Buttons />
        </section>
      </main>
      <footer><span>{APP}</span><span>Free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
    </>
  );
}

mount(<Page />, { long: true });
