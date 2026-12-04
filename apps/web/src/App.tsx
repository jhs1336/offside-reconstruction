import { useState } from 'react';
import { CalibrationView } from './calibration/CalibrationView';
import { DetectionView } from './detection/DetectionView';
import { ContactLabelView } from './labels/ContactLabelView';
import { PoseLabelView } from './labels/PoseLabelView';
import { Viewer } from './scene/Viewer';
import { SelectionView } from './selection/SelectionView';
import { FrameSelector } from './video/FrameSelector';
import { SequenceViewer } from './video/SequenceViewer';
import './App.css';

type AppView = 'frames' | 'sequence' | 'calibration' | 'detection' | 'selection' | 'scene' | 'labels' | 'pose-labels';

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
          aria-pressed={view === 'detection'}
          onClick={() => setView('detection')}
        >
          Player detection
        </button>
        <button
          type="button"
          aria-pressed={view === 'selection'}
          onClick={() => setView('selection')}
        >
          Offside selection
        </button>
        <button
          type="button"
          aria-pressed={view === 'scene'}
          onClick={() => setView('scene')}
        >
          3D viewer
        </button>
        <button
          type="button"
          aria-pressed={view === 'labels'}
          onClick={() => setView('labels')}
        >
          Contact labels
        </button>
        <button
          type="button"
          aria-pressed={view === 'pose-labels'}
          onClick={() => setView('pose-labels')}
        >
          Pose labels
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
      <div hidden={view !== 'detection'}>
        <DetectionView active={view === 'detection'} />
      </div>
      <div hidden={view !== 'selection'}>
        <SelectionView active={view === 'selection'} />
      </div>
      <div hidden={view !== 'scene'}>
        <Viewer active={view === 'scene'} />
      </div>
      <div hidden={view !== 'labels'}>
        <ContactLabelView active={view === 'labels'} />
      </div>
      <div hidden={view !== 'pose-labels'}>
        <PoseLabelView active={view === 'pose-labels'} />
      </div>
    </>
  );
}

export default App;

