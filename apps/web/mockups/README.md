# Design mockups

Temporary. Nine looks for the main application screen, all showing the same real incident, and eleven for the
[landing page](#landing-pages). Nothing in `src/` imports from here, and the production build does not include it.

**Look at them:** `pnpm dev`, then open <http://localhost:5173/mockups/>. No backend is needed. `[` and `]` move
between those of the same section.

**Delete one:** delete its folder. The list and the bar at the top find what is left.

**Delete all of it, once one is chosen and rebuilt in `src/`:** delete `apps/web/mockups/`.

| Folder | Idea | Made with |
| --- | --- | --- |
| `suite2/` | Third round. Suite refined: one number per player everywhere, linked views, quieter controls | Design skill |
| `suite/` | Second round. Studio's layout with the process along the top; side bars stay put | Conventional |
| `studio/` | Video editing suite | Conventional |
| `workspace/` | Light product dashboard | Conventional |
| `guided/` | One question at a time | Conventional |
| `matchday/` | Live TV graphics | Design skill |
| `survey/` | Engineering drawing | Design skill |
| `library/` | Incident list beside the open one, like mail | Conventional |
| `canvas/` | Floating tools over the 3D, light and dark | Conventional |

Suite and Suite 2 start at the first step. Add `#pitch`, `#players`, `#teams`, `#bodies` or `#offside` to the address
to open at that step with the ones before it done. `_shared/flow/` is only used by these two: the process, the
picture windows and the incident's details. `_shared/matchday/` is the Matchday screen, which they also open as a result.

`_shared/` holds what they have in common: the incident's data, the footage with its overlays, and the 3D scene,
each coloured by the mockup. `_shared/media/` (one saved scene, its body meshes and 17 frames), `library/media/` (thumbnails) and the previews show
match footage, so git ignores them and the mockups only run where those files are.

Real: every number, the overlays, the bodies, the frames, the passes found. Made up: names such as "Attacker A", "saved"
messages, and how long rebuilding takes. Changing something marks later steps out of date but never changes a number.
Buttons that would leave the screen say they are not wired up. Fonts come from Google Fonts here; the chosen design
should ship its own.

## Landing pages

The page people arrive at: what the app is, and the way into the website or the Windows download. The second round
puts together what worked in `landing-viewer`, `landing-guided` and `landing-product`: the dark look close to the app's,
the header, the worked call, the website and download table, the questions, and the closing line. The third round is
`landing-tour` again with what was asked for: four plain steps across the top, a close-up only on request, a bar between
the footage and the 3D, and a chosen set of features. Its two pages are the ones being worked on now, changed in place
rather than copied. They differ in colour, in the top of the page, in how the features are laid out, in the zoom, and in how
the bar is brought out.

| Folder | Idea | Shows the app as | Made with |
| --- | --- | --- | --- |
| `landing-tour2/` | Third round. Dark. Title, text and both buttons, then the window. A magnifying glass opens the close-up in the corner, a switch on the footage brings out the bar to the 3D, and the features stand two by two | Live 3D | Conventional |
| `landing-light/` | Third round. White. The window right under the title. The whole picture zooms in, the bar waits at the edge of the footage, and each feature has a large picture | Live 3D | Conventional |
| `landing-tour/` | Second round. One window: a call worked through in four steps, which is then the app's viewer to play with | Live 3D | Conventional |
| `landing-scroll/` | Second round. "How it works" is a call down the page, and each of its four pictures can be used | Live 3D | Conventional |
| `landing-pitchside/` | Second round. Full-screen 3D that asks whether number 11 was offside; two questions answered on the pitch, then the measurement | Live 3D | Conventional |
| `landing-viewer/` | The app's 3D viewer first, on three real calls | Live 3D | Conventional |
| `landing-guided/` | One call worked through in four small steps, ending in a flight into the 3D | Live 3D | Conventional |
| `landing-product/` | The classic product page, with website and download compared in a table | Pictures | Conventional |
| `landing-steps/` | The result first, then the six steps beside a picture that stays | Pictures | Conventional |
| `landing-flag/` | The visitor is the assistant referee: flag up or down for three passes, then the 3D answer | Live 3D | Design skill |
| `landing-painted/` | A headline painted on the grass that only reads from the TV camera; scrolling walks to the line | Live 3D | Design skill |

`_shared/landing/` holds what they share. `facts.ts` has the app's name, the website's limits, the table and the questions, so a change
there changes every page. `Guide.tsx` is the window of the third round and `features.tsx` the pictures of its features. `straight.ts` takes the lens's bend out of a frame, as the 3D is drawn without one, and what is drawn over the two (line, distance, numbers) is one drawing over both: moving the bar only changes what is under it. `fit.tsx` is the step of `landing-scroll` where the pitch lines are dragged. `parts.tsx` and `moment.tsx` are the table, the ± scale, parts of screenshots and the step where the pass is found. `Viewer.tsx` is the app's own 3D (`src/app/incident/World`) set in a page that still scrolls; `Daylight.tsx` is
the same reconstruction by day, for `landing-painted`. `media/` has four calls as the app answered them, the clips
before them, and screenshots of the app. Git ignores it.

Real: the calls, every distance and its ±, the bodies, the screenshots (the project's name in them was changed), and the touches on the timeline, read off a screenshot. The one-page report was drawn by the app's own code
(`backend/api/report.py`), with a decision and a note written for it. The corrections picture is drawn with the app's own menus and options. Simplified: "Find the pass automatically" runs to frame 757, which was chosen by hand for this call. The app's search finds the same pass (left foot, 83% sure) three frames later, at 760. Assumed, from
`docs/release-plan.md`: the website's limits, that calls are saved in the browser, that there is no account, and a Windows installer.
The two buttons lead nowhere yet.

**Before one goes public:** the clips, frames and screenshots show broadcast match footage, which needs permission or other
footage. `landing-painted` has none in its 3D part, only in its one screenshot of the app. The bodies of one call are 6 to 8 MB,
which should be made smaller. Fonts come from Google Fonts, except in `landing-viewer`, `landing-product`, `landing-tour` and `landing-tour2`.
