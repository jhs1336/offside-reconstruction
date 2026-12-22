import { mockups } from './MockBar';
import { mount } from './mount';
import './gallery.css';

/** Screenshots, where one was taken (kept out of git: they show footage). */
const PREVIEWS = import.meta.glob<string>('../*/preview.jpg', { eager: true, query: '?url', import: 'default' });

mount(
  <main className="gallery">
    <h1>Design mockups</h1>
    <p>The same screen and the same real incident each time. In a mockup, press [ and ] to move between them.</p>
    <ul>
      {mockups.map((m) => (
        <li key={m.folder}>
          <a href={m.url}>
            {PREVIEWS[`../${m.folder}/preview.jpg`] ? <img loading="lazy" src={PREVIEWS[`../${m.folder}/preview.jpg`]} alt="" /> : null}
            <h2>{m.title}</h2>
          </a>
          <p>{m.idea}</p>
          <p>{m.look}</p>
          <p className="gallery__made">
            {m.madeWith === 'Design skill' ? 'Made with the design skill.' : 'Conventional app design.'} Folder: {m.folder}
          </p>
        </li>
      ))}
    </ul>
  </main>,
);
