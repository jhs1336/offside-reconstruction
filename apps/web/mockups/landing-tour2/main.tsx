/** Dark, close to the app: the guided call in four plain steps, which is then the app's own viewer, and the features with pictures that can be used. */
import { useRef, type ReactNode } from 'react';
import '@fontsource-variable/archivo/standard.css';
import { APP, HOW, LICENCE, QUESTIONS } from '../_shared/landing/facts';
import { BodyParts, Corrections, PassList, Results } from '../_shared/landing/features';
import { Guide, type GuideHandle, type Look } from '../_shared/landing/Guide';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Compare } from '../_shared/landing/parts';
import { mount } from '../_shared/mount';
import './style.css';

const Buttons = ({ large = false }: { readonly large?: boolean }) => (
  <div className="buttons" data-large={large || undefined}>
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

const FEATURES: readonly { readonly name: string; readonly text: string; readonly picture: ReactNode }[] = [
  { name: 'Every body part measured', text: 'Head, shoulders, body, legs and feet each have their own distance to the line, and the one furthest forward decides. Hands and arms never count.', picture: <BodyParts /> },
  { name: 'Finds the passes for you', text: 'It searches the video for touches of the ball and lists them with their times. Pick the one you mean.', picture: <PassList /> },
  { name: 'Every step can be corrected', text: 'The app does the work, and you have the last word: move a pitch line, change a team, add a player. Undo it, redo it, or go back to an earlier answer.', picture: <Corrections /> },
  { name: 'Something to show', text: 'Put the result on a full screen, save it as a picture, or keep a one-page PDF with the footage, the 3D and your decision.', picture: <Results /> },
];
const VIEWER: readonly { readonly name: string; readonly text: string; readonly show: string; readonly look: Partial<Look> }[] = [
  { name: 'A ± on every distance', text: 'You see how far a measurement could be off. When the gap is smaller than that, the app says it is too close to tell.', show: 'See a call too close to tell', look: { id: 'close' } },
  { name: 'Any angle you like', text: 'Look along the offside line, side on, from above, or from where the TV camera stood.', show: 'Look along the line', look: { view: 'line' } },
  { name: 'The 3D against the video', text: 'Slide from one to the other to check that everyone stands where they stood.', show: 'Slide between the two', look: { shown: 'footage', slide: true } },
];

function Page() {
  const guide = useRef<GuideHandle>(null);
  return (
    <>
      <header className="top">
        <a className="top__name" href="#top">{APP}</a>
        <nav aria-label="Page"><a href="#how">How it works</a><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
        <Buttons />
      </header>
      <main id="top">
        <section className="hero">
          <h1>Was it offside? Check it yourself.</h1>
          <p>Turn one video of a match into a 3D scene, with the offside line and every attacker’s distance to it. Free, on the web or on Windows.</p>
          <Buttons large />
          <p className="hero__try">Try it here first, on a real call: four short steps, about a minute.</p>
        </section>
        <Guide ref={guide} zoom="corner" bar="switch" />

        <section className="block" id="how">
          <h2>How it works</h2>
          <p className="block__lead">The same four steps on your own video, in a few minutes. The app does the work and you check it.</p>
          <table className="how">
            <thead><tr><th scope="col">Step</th><th scope="col">The app</th><th scope="col">You</th></tr></thead>
            <tbody>{HOW.map(([name, app, you], i) => <tr key={name}><th scope="row"><b>{i + 1}</b>{name}</th><td>{app}</td><td>{you}</td></tr>)}</tbody>
          </table>
        </section>

        <section className="block" id="features">
          <h2>Features</h2>
          <ul className="features">{FEATURES.map((f) => <li key={f.name}>{f.picture}<h3>{f.name}</h3><p>{f.text}</p></li>)}</ul>
          <ul className="viewer">
            {VIEWER.map((v) => <li key={v.name}><h3>{v.name}</h3><p>{v.text}</p><button type="button" className="button" onClick={() => guide.current?.open(v.look)}>{v.show}</button></li>)}
          </ul>
        </section>

        <section className="block" id="compare">
          <h2>Website or download?</h2>
          <p className="block__lead">It is the same app, free both ways. Start with the website, and take the download when you want whole matches.</p>
          <Compare />
        </section>

        <section className="block questions" id="questions">
          <h2>Common questions</h2>
          <div>{QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
        </section>

        <section className="last">
          <h2>Got a call you still argue about?</h2>
          <Buttons large />
        </section>
      </main>
      <footer><span>{APP}</span><span>Free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
    </>
  );
}

mount(<Page />, { long: true });
