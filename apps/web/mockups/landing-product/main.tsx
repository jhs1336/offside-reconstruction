/** The classic product page: a claim, a picture of the app, its features, and the website and the download side by side. */
import { appShot } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS } from '../_shared/landing/facts';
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

const ROWS: readonly { readonly shot: string; readonly alt: string; readonly name: string; readonly text: string; readonly more: readonly string[] }[] = [
  {
    shot: 'matchday', alt: 'The Matchday view: the line across the 3D pitch, and an attacker 112 cm beyond it, give or take 47 cm',
    name: 'The line, and everyone’s distance to it',
    text: 'The offside line stands at the second-last defender or the ball. Pick an attacker to see how far they are beyond it, which part of the body decides it, and how far the measurement could be off.',
    more: ['A ± on every distance, and “too close to tell” when it is', 'Head, shoulders, knees and feet, each with its distance'],
  },
  {
    shot: 'bodies', alt: 'The Bodies step: skeletons over the footage, and the same players in 3D',
    name: 'Players rebuilt in 3D',
    text: 'Each player in the frame becomes a body in the same pose, standing on the same spot. Turn the scene and look along the line, from above, or from the touchline.',
    more: ['Checked against the footage, part by part', 'Views from the TV camera, pitchside, along the line and above'],
  },
  {
    shot: 'pitch', alt: 'The Pitch step: blue lines drawn over the painted lines of the penalty area',
    name: 'Yours to correct',
    text: 'The app works through six steps by itself and shows what it found in each. Drag a line, change a team or add a missed player, and only what depends on it is worked out again.',
    more: ['Undo and redo', 'Go back to an earlier answer at any time'],
  },
];

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <nav aria-label="Page"><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
      <Buttons />
    </header>
    <main id="start">
      <section className="hero">
        <div>
          <h1>Check an offside call in 3D</h1>
          <p>{APP} rebuilds the moment of the pass from an ordinary match video and measures every attacker against the line.</p>
          <Buttons />
          <p className="hero__small">Free and open source. No account needed.</p>
        </div>
        <img src={appShot('offside')} alt="The app, with an attacker 112 cm beyond the offside line in the footage and in 3D" />
      </section>

      <section className="rows" id="features">
        {ROWS.map((r) => (
          <article key={r.shot}>
            <div>
              <h2>{r.name}</h2>
              <p>{r.text}</p>
              <ul>{r.more.map((m) => <li key={m}>{m}</li>)}</ul>
            </div>
            <img src={appShot(r.shot)} alt={r.alt} loading="lazy" />
          </article>
        ))}
      </section>

      <section className="also">
        <h2>Also in the app</h2>
        <dl>
          <div><dt>Find passes</dt><dd>Searches the video for touches of the ball, so you do not have to look for the frame.</dd></div>
          <div><dt>Matchday view</dt><dd>The result on a full screen, ready to show or save as a picture.</dd></div>
          <div><dt>Report</dt><dd>One page as a PDF: the footage, the 3D, the distance and your conclusion.</dd></div>
          <div><dt>Projects</dt><dd>Export a call as one file and open it on another computer.</dd></div>
        </dl>
      </section>

      <section className="compare" id="compare">
        <h2>Website or download?</h2>
        <p>They are the same app. Start with the website, and take the download when you want whole matches.</p>
        <Compare />
      </section>

      <section className="questions" id="questions">
        <h2>Questions</h2>
        <div>{QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
      </section>

      <section className="last">
        <div><h2>Try it with a clip you have</h2><p>The website needs nothing but a browser.</p></div>
        <Buttons />
      </section>
    </main>
    <footer><span>{APP}</span><span>Open source, {LICENCE}</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
