import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/archivo/wdth.css'
import './app/app.css'
import { App } from './app/App.tsx'
import { DevDoor } from './app/dev/DevDoor.tsx'
import { watchDoor } from './app/dev/door.ts'

// The developer tools: left out of a build made without their key.
if (__DEV_TOOLS__) watchDoor()

createRoot(document.getElementById('root')!).render(
  <StrictMode>{__DEV_TOOLS__ ? <DevDoor><App /></DevDoor> : <App />}</StrictMode>,
)
