import { useState } from 'react';
import { CalibrationView } from './calibration/CalibrationView';
import { Viewer } from './scene/Viewer';
import { FrameSelector } from './video/FrameSelector';
import { SequenceViewer } from './video/SequenceViewer';
import './App.css';

type AppView = 'frames' | 'sequence' | 'calibration' | 'scene';

/**
 * Both views stay mounted so switching keeps their state (the loaded video,
 * the selected frame, the 3D display options). The hidden view is paused.
 */
function App() {
  const [view, setView] = useState<AppView>('frames');
  return (
    <>
      <nav className="app-nav" aria-label="Views">
        <button
          type="button"
          aria-pressed={view === 'frames'}
          onClick={() => setView('frames')}
        >
          Frame selection
        </button>
        <button
          type="button"
          aria-pressed={view === 'sequence'}
          onClick={() => setView('sequence')}
        >
          Frame sequence
        </button>
        <button
          type="button"
          aria-pressed={view === 'calibration'}
          onClick={() => setView('calibration')}
        >
          Calibration
        </button>
        <button
          type="button"
          aria-pressed={view === 'scene'}
          onClick={() => setView('scene')}
        >
          3D viewer
        </button>
      </nav>
      <div hidden={view !== 'frames'}>
        <FrameSelector active={view === 'frames'} />
      </div>
      <div hidden={view !== 'sequence'}>
        <SequenceViewer active={view === 'sequence'} />
      </div>
      <div hidden={view !== 'calibration'}>
        <CalibrationView active={view === 'calibration'} />
      </div>
      <div hidden={view !== 'scene'}>
        <Viewer active={view === 'scene'} />
      </div>
    </>
  );
}

export default App;

