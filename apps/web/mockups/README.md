# Design mockups

Temporary. Nine looks for the main application screen, all showing the same real incident. Nothing in `src/`
imports from here, and the production build does not include it.

**Look at them:** `pnpm dev`, then open <http://localhost:5173/mockups/>. No backend is needed. `[` and `]` move
between them.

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
