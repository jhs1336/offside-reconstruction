/** What is only there where the backend is on the user's own computer: choosing any file, and the desktop app looking after itself. */
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from './App';
import { untilItIsBack } from './this-app';

const INCIDENT = `inc_${'a'.repeat(32)}`;
const DESKTOP = { open_local_files: true, choose_files: true, keeps_projects: true, longest_search_s: null, largest_video_mb: null, longest_video_s: null, developer_tools: false, looks_after_itself: true };
const ABOUT = { version: '1.0', runs_on: 'xpu', folder: 'C:\\Users\\x\\AppData\\Local\\offside', is_usual: true, projects_bytes: 84_000_000, cache_bytes: 1_200_000_000, free_bytes: 90_000_000_000, busy: false };

/** What the backend answers, by request; a list is gone through one by one. */
let answers: Record<string, [number, unknown] | [number, unknown][]>;
let calls: string[];

beforeEach(() => {
  calls = [];
  answers = {
    'GET /api/features': [200, DESKTOP],
    'GET /api/videos': [200, [{ path: 'D:\\Games\\final.mkv', file_name: 'final.mkv', folder: 'D:/Games', size_bytes: 4_000_000_000 }]],
    'GET /api/incidents': [200, []],
    'GET /api/scenes': [200, []],
    'GET /api/projects/deleted': [200, []],
    'GET /api/models/replaced': [200, []],
    'GET /api/app': [200, ABOUT],
  };
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => {
    const key = `${init?.method ?? 'GET'} ${String(input)}`;
    calls.push(typeof init?.body === 'string' ? `${key} ${init.body}` : key);
    const answer = answers[key];
    const [status, body] = answer === undefined ? [404, { detail: 'not found' }] : Array.isArray(answer[0]) ? ((answer as [number, unknown][]).length > 1 ? (answer as [number, unknown][]).shift()! : (answer as [number, unknown][])[0]) : (answer as [number, unknown]);
    return { ok: status < 400, status, statusText: '', json: async () => body };
  }));
});
afterEach(() => {
  vi.unstubAllGlobals();
  location.hash = '';
});
const open = (hash: string) => {
  location.hash = hash;
  return render(<App />);
};

describe('choosing a video', () => {
  it('opens Windows’ own dialog, and the file that was chosen there', async () => {
    answers['POST /api/videos/choose'] = [200, { path: 'E:\\Cup\\semi final.mp4' }];
    open('#/new');
    expect(await screen.findByRole('heading', { name: 'Games' })).toBeInTheDocument(); // one that was chosen before
    expect(screen.queryByLabelText(/file’s path/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Choose a file' }));
    await waitFor(() => expect(new URLSearchParams(location.hash.split('?')[1]).get('video')).toBe('E:\\Cup\\semi final.mp4'));
  });
  it('stays where it is when nothing was chosen, and says why it did not work', async () => {
    answers['POST /api/videos/choose'] = [[200, { path: null }], [409, { detail: 'The window to choose a video is open already.' }]];
    answers['GET /api/videos'] = [200, []];
    open('#/new');
    expect(await screen.findByText(/Choose a file from anywhere on this computer/)).toBeInTheDocument();
    const button = screen.getByRole('button', { name: 'Choose a file' });
    fireEvent.click(button);
    expect(button).toBeDisabled(); // the dialog is open
    await waitFor(() => expect(button).toBeEnabled());
    expect(location.hash).toBe('#/new');
    fireEvent.click(button);
    expect(await screen.findByText('The window to choose a video is open already.')).toBeInTheDocument();
  });
  it('is by its path where there is no such dialog', async () => {
    answers['GET /api/features'] = [200, { ...DESKTOP, choose_files: false, looks_after_itself: false }];
    open('#/new');
    expect(await screen.findByLabelText(/file’s path/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Choose a file' })).not.toBeInTheDocument();
  });
  it('for an imported project, whose video is somewhere else, says when it is another one', async () => {
    answers['POST /api/projects/import'] = [201, { project_id: 'prj_2', incident_id: INCIDENT, name: 'Final', copy_of_one_here: false, video_found: false, left_out: [] }];
    answers['POST /api/videos/choose'] = [200, { path: 'E:\\x.mp4' }];
    answers[`POST /api/incidents/${INCIDENT}/open`] = [[409, { detail: 'final.mkv is not where it was.' }], [200, { id: 'vid_1', status: 'ready' }]];
    open('#/');
    fireEvent.change(await screen.findByLabelText('A project’s file'), { target: { files: [new File(['x'], 'final.offside.zip')] } });
    const said = within((await screen.findByText('Imported Final')).parentElement!);
    expect(said.getByText(/show where it is/)).toBeInTheDocument();
    fireEvent.click(said.getByRole('button', { name: 'Find the video' }));
    expect(await said.findByText('That is another video.')).toBeInTheDocument();
    fireEvent.click(said.getByRole('button', { name: 'Find the video' }));
    await waitFor(() => expect(said.queryByRole('button', { name: 'Find the video' })).not.toBeInTheDocument());
  });
});

describe('the desktop app', () => {
  const storage = async () => {
    open('#/');
    const summary = await screen.findByText('Storage and graphics card');
    const details = summary.closest('details')!;
    act(() => {
      details.open = true;
      details.dispatchEvent(new Event('toggle'));
    });
    await within(details).findByText(/Projects: 84 MB/);
    return within(details);
  };
  it('says where everything is, and empties the cache', async () => {
    const it = await storage();
    expect(it.getByText(ABOUT.folder)).toBeInTheDocument();
    expect(it.getByText('The models run on: Intel Arc graphics')).toBeInTheDocument();
    answers['DELETE /api/cache'] = [200, {}];
    answers['GET /api/app'] = [200, { ...ABOUT, cache_bytes: 20_000 }];
    fireEvent.click(it.getByRole('button', { name: 'Empty' }));
    expect(await it.findByText(/Cache: empty/)).toBeInTheDocument();
    expect(it.getByRole('button', { name: 'Empty' })).toBeDisabled();
  });
  it('moves the projects once that is confirmed, and not before', async () => {
    const it = await storage();
    answers['POST /api/app/folder/choose'] = [200, { folder: 'D:\\offside', how: 'move', bytes: 1_284_000_000 }];
    fireEvent.click(it.getByRole('button', { name: 'Move' }));
    expect(await it.findByText(/Move everything \(1\.3 GB\) to D:\\offside\? The app starts again\./)).toBeInTheDocument();
    fireEvent.click(it.getByRole('button', { name: 'Cancel' }));
    expect(calls.filter((c) => c.startsWith('POST /api/app/folder '))).toEqual([]);
    fireEvent.click(it.getByRole('button', { name: 'Move' }));
    await it.findByText(/Move everything/);
    await waitFor(() => expect(it.getAllByRole('button', { name: 'Move' })[1]).toBeEnabled());
    answers['POST /api/app/folder'] = [202, null];
    fireEvent.click(it.getAllByRole('button', { name: 'Move' })[1]);
    expect(await screen.findByText('Starting again')).toBeInTheDocument();
    expect(calls).toContain('POST /api/app/folder {"folder":"D:\\\\offside"}');
  });
  it('says what is wrong with a folder', async () => {
    const it = await storage();
    answers['POST /api/app/folder/choose'] = [409, { detail: 'Nothing can be saved in that folder. Choose another one.' }];
    fireEvent.click(it.getByRole('button', { name: 'Move' }));
    expect(await it.findByText('Nothing can be saved in that folder. Choose another one.')).toBeInTheDocument();
  });
  it('is not stopped for that while something runs', async () => {
    answers['GET /api/app'] = [200, { ...ABOUT, busy: true }];
    const it = await storage();
    for (const name of ['Move', 'Change']) expect(it.getByRole('button', { name })).toBeDisabled();
    expect(it.getByRole('button', { name: 'Open folder' })).toBeEnabled();
  });
  it('has none of this where the backend was started otherwise', async () => {
    answers['GET /api/features'] = [200, { ...DESKTOP, looks_after_itself: false }];
    open('#/');
    await screen.findByText(/No incidents yet/);
    expect(screen.queryByText('Storage and graphics card')).not.toBeInTheDocument();
  });

  it('is loaded again as soon as it is back, and not while the old one is still there', async () => {
    const reload = vi.fn();
    const back: (() => Promise<{ ok: boolean }>)[] = [
      async () => ({ ok: false }), // the old one, which has not ended yet
      () => Promise.reject(new TypeError('nobody is there')),
      async () => ({ ok: true }), // the page that says it starts
    ];
    vi.stubGlobal('fetch', vi.fn(() => back.shift()!()));
    await untilItIsBack(reload);
    expect(reload).toHaveBeenCalledOnce();
    expect(back).toEqual([]);
  });

  it('is told that a page is open by one tab only, for as long as it is', async () => {
    const lines: { url: string; closed: boolean }[] = [];
    vi.stubGlobal('EventSource', class {
      line: { url: string; closed: boolean };
      constructor(url: string) { lines.push((this.line = { url, closed: false })); }
      close() { this.line.closed = true; }
    });
    // One holds the lock at a time, and the next one gets it after that.
    const waiting: (() => void)[] = [];
    let held = false;
    const request = async (_: string, { signal }: { signal: AbortSignal }, hold: () => Promise<void>) => {
      if (held) await new Promise<void>((go) => waiting.push(go));
      if (signal.aborted) return;
      held = true;
      await hold();
      held = false;
      waiting.shift()?.();
    };
    vi.stubGlobal('navigator', Object.assign(Object.create(navigator), { locks: { request } }));
    const first = open('#/');
    await waitFor(() => expect(lines).toEqual([{ url: '/api/app/open', closed: false }]));
    render(<App />);
    await act(async () => void (await new Promise((done) => setTimeout(done, 20))));
    expect(lines).toHaveLength(1);
    first.unmount();
    await waitFor(() => expect(lines).toEqual([{ url: '/api/app/open', closed: true }, { url: '/api/app/open', closed: false }]));
  });
});
