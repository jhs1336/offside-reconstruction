import { useMemo, useState } from 'react';
import { FeaturesContext, useLoadedFeatures } from './features';
import { Workspace } from './incident/Workspace';
import { Library } from './library/Library';
import { NewIncident } from './moment/NewIncident';
import { isDemo } from '../site/demos';
import { Gate } from '../site/Gate';
import { WEBSITE } from '../site/on';
import { SiteLibrary } from '../site/SiteLibrary';
import { go, parseRoute, useHash } from './route';
import { useStayOpen } from './this-app';
import { Boundary } from './ui/Boundary';
import { Alert, Button } from './ui/controls';

function Screen({ route, onAgain }: { readonly route: ReturnType<typeof parseRoute>; readonly onAgain: () => void }) {
  switch (route.screen) {
    case 'incident': {
      const incident = <Workspace key={route.id} id={route.id} step={route.step} onAgain={onAgain} />;
      return WEBSITE && !isDemo(route.id) ? <Gate need={{ incident: route.id }} frames={route.step === 'moment'}>{incident}</Gate> : incident;
    }
    case 'new': {
      const choosing = <NewIncident video={route.video} at={route.at} />;
      return WEBSITE && route.video !== null ? <Gate need={{ video: route.video }} frames>{choosing}</Gate> : choosing;
    }
    default:
      return WEBSITE ? <SiteLibrary /> : <Library />;
  }
}

export function App() {
  const hash = useHash();
  const route = useMemo(() => parseRoute(hash), [hash]);
  /** Goes up to open the screen afresh. */
  const [round, setRound] = useState(0);
  const again = () => setRound((n) => n + 1);
  const features = useLoadedFeatures();
  useStayOpen(features?.looks_after_itself === true);
  return (
    <Boundary
      key={`${route.screen} ${route.screen === 'incident' ? route.id : ''} ${round}`}
      instead={(error) => (
        <div className="empty">
          <Alert tone="bad" title="This page stopped working">
            <p>Everything you did up to here is saved. What went wrong: {error.message}</p>
            <div className="actions">
              <Button onClick={again}>Open it again</Button>
              {route.screen === 'library' ? null : <Button onClick={() => go({ screen: 'library' })}>All incidents</Button>}
            </div>
          </Alert>
        </div>
      )}
    >
      <FeaturesContext value={features}><Screen route={route} onAgain={again} /></FeaturesContext>
    </Boundary>
  );
}
