import { mockups, type Meta } from './MockBar';
import { mount } from './mount';
import './gallery.css';

/** Screenshots, where one was taken (kept out of git: they show footage). */
const PREVIEWS = import.meta.glob<string>('../*/preview.jpg', { eager: true, query: '?url', import: 'default' });

const SECTIONS: readonly { readonly name: string; readonly section: Meta['section']; readonly about: string }[] = [
  { name: 'Landing pages', section: 'Landing pages', about: 'The page people arrive at: what the app is, and the way into the website or the download. The first two are the third round, made from Guided viewer and what you picked out of the others. The three after them are the second round.' },
  { name: 'Main screen', section: undefined, about: 'The same screen and the same real incident each time.' },
];

mount(
  <main className="gallery">
    <h1>Design mockups</h1>
    <p>In a mockup, press [ and ] to move between those of its section.</p>
    {SECTIONS.map(({ name, section, about }) => (
      <section key={name}>
        <h2>{name}</h2>
        <p>{about}</p>
        <ul>
          {mockups.filter((m) => m.section === section).map((m) => (
            <li key={m.folder}>
              <a href={m.url}>
                {PREVIEWS[`../${m.folder}/preview.jpg`] ? <img loading="lazy" src={PREVIEWS[`../${m.folder}/preview.jpg`]} alt="" /> : null}
                <h3>{m.title}</h3>
              </a>
              <p>{m.idea}</p>
              <p>{m.look}</p>
              <p className="gallery__made">
                {m.madeWith === 'Design skill' ? 'Made with the design skill.' : 'Conventional design.'} Folder: {m.folder}
              </p>
            </li>
          ))}
        </ul>
      </section>
    ))}
  </main>,
);
