import { useMemo } from 'react';
import { Workspace } from './incident/Workspace';
import { Library } from './library/Library';
import { NewIncident } from './moment/NewIncident';
import { parseRoute, useHash } from './route';

export function App() {
  const hash = useHash();
  const route = useMemo(() => parseRoute(hash), [hash]);
  switch (route.screen) {
    case 'incident':
      return <Workspace key={route.id} id={route.id} step={route.step} />;
    case 'new':
      return <NewIncident video={route.video} at={route.at} />;
    default:
      return <Library />;
  }
}
