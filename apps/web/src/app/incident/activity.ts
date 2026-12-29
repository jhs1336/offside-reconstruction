/**
 * What is being worked on and what comes after it, in the user's words: what
 * each part is for, and whether anything on the open step has to wait for it.
 */
import type { StepId } from '../route';
import { PART_LABEL, type Part } from './plan';
import { JUST_STARTED, timeLeft, type Run } from './run';
import type { JobId, Making } from './use-incident';

/** Everything the list is worked out from. */
export interface Situation {
  readonly step: StepId;
  /** The part of following the play that is running, and how far it is. */
  readonly part: Part | null;
  readonly run: Run;
  /** Parts still to be made after it, in order. */
  readonly todo: readonly Part[];
  /** They start by themselves: the video is open, and there is no answer yet or the user asked for them. */
  readonly byItself: boolean;
  /** What following the play cannot start without, when that is not there. */
  readonly missing: 'people' | 'feet' | null;
  readonly job: Making | null;
  /** The rebuild's work, done ahead. Nothing waits for it. */
  readonly ahead: Making | null;
  /** The pitch is being fitted for the first time, or looked at again with the frames around it. */
  readonly pitch: 'fitting' | 'around' | null;
  readonly bodiesQueued: boolean;
  /** Seconds they usually take. */
  readonly bodiesUsual: number | null;
  /** The user stopped it: nothing starts until they go on with it. */
  readonly held: boolean;
  /** Parts that were tried and did not work. */
  readonly failed: readonly { readonly part: Part; readonly message: string }[];
}

export interface Doing {
  readonly id: string;
  readonly label: string;
  /** What it gives. */
  readonly why: string;
  readonly run: Run;
  /** Seconds it usually takes. */
  readonly usual: number | null;
  /** The step that shows it itself. */
  readonly shownOn?: StepId;
}
export interface Next {
  readonly id: string;
  readonly label: string;
  readonly why: string;
  readonly usual: number | null;
  /** What it waits for besides its turn. */
  readonly when: string | null;
}
export interface Activity {
  readonly now: readonly Doing[];
  readonly next: readonly Next[];
  readonly failed: readonly { readonly id: string; readonly label: string; readonly message: string }[];
  /** Stopped by the user, with something left to make. */
  readonly held: boolean;
  /** Whether the open step has to wait. */
  readonly verdict: { readonly wait: boolean; readonly title: string; readonly text: string };
  /** What happens to all this when the incident is left (null: nothing is running). */
  readonly leaving: string | null;
}

const WHY: Readonly<Record<Part, string>> = {
  moment: 'Whether the ball is touched at this frame. If another frame fits better, you are told.',
  camera: 'Where the camera points in each frame, to put everyone who runs on the pitch.',
  tracks: 'Who is a referee, and close calls between the teams.',
  places: 'Who is in the air, and how high.',
  ball: 'The ball, if this frame does not show it, and its height.',
};
/** Seconds each usually takes: the middle of this project's saved runs. */
export const USUAL: Readonly<Record<Part, number>> = { moment: 75, camera: 60, tracks: 90, places: 5, ball: 25 };
const JOB_WHY: Readonly<Record<JobId, string>> = {
  detect: 'Everyone in the frame, and the ball. The teams and the bodies are made from this.',
  feet: 'Where everyone stands on the pitch.',
  ahead: 'Done early, so that the Bodies step takes seconds. Nothing waits for it.',
  bodies: 'What the offside line is measured on.',
  refresh: 'What an older model made is made again with the current one, and so is what rests on it.',
};
const JOB_STEP: Readonly<Partial<Record<JobId, StepId>>> = { detect: 'players', feet: 'players', bodies: 'bodies' };

function verdictOf(s: Situation): Activity['verdict'] {
  const go = (text: string, title = 'No need to wait here') => ({ wait: false, title, text });
  const wait = (title: string, text: string) => ({ wait: true, title, text });
  if (s.job?.id === 'bodies' && s.step !== 'moment') {
    return wait('Offside waits for the bodies', 'You can look round every step. Leave the pitch and the people as they are: changing them now would put the bodies out of date.');
  }
  if (s.job?.id === 'refresh') return wait('Better to wait', 'You can look round every step. Leave everything as it is until this is done: a change now could be lost. The answer you had stays in Earlier answers.');
  switch (s.step) {
    case 'moment':
      return go('Another frame starts a new incident, so choose it before you correct much in this one.');
    case 'pitch':
      if (s.pitch === 'fitting') return wait('Wait for the lines', 'You can go on when they have been fitted.');
      if (s.pitch === 'around') return wait('Better to wait here', 'The pitch is fitted again when the camera has been followed, which usually makes it better. You can place lines meanwhile.');
      return go('Go on when the lines look right. If you change the pitch later, the camera may have to be followed again.');
    case 'players':
      if (s.job === null && s.missing === 'people') return wait('Nobody has been found yet', 'Everything after this rests on the people in the frame.');
      if (s.job !== null) return wait('Wait here a moment', s.job.id === 'detect' ? 'Teams opens when everyone has been found.' : 'Teams opens when it is known where everyone stands.');
      return go(`Correct people${s.todo.includes('ball') || s.part === 'ball' ? ', place the ball' : ''} or go on: what you change is kept. The list can still change by itself where you changed nothing.`);
    case 'teams':
      return go('Choose who attacks and go on. A close call between the teams can still settle by itself. Whoever you set stays as you set them.');
    case 'bodies':
      return s.bodiesQueued ? go('Rebuilding starts by itself after the parts below.', 'Nothing more to press') : go('Press Rebuild in 3D whenever you are ready. It starts after the parts below, as who is in the air decides where their body goes.', 'You can go on');
    default:
      return go(s.bodiesQueued ? 'The answer here is from before. It is brought up to date when the parts below are done.' : 'The answer here stays as it is until these are done.');
  }
}

/** Null: nothing is running and nothing is lined up. */
export function activityOf(s: Situation): Activity | null {
  const now: Doing[] = [];
  if (s.pitch === 'fitting') now.push({ id: 'pitch', label: 'Finding the pitch lines', why: 'Everything after it stands on the pitch.', run: JUST_STARTED, usual: null, shownOn: 'pitch' });
  if (s.job !== null) now.push({ id: s.job.id, label: s.job.label, why: JOB_WHY[s.job.id], run: s.job.run, usual: s.job.usual, shownOn: JOB_STEP[s.job.id] });
  if (s.ahead !== null) now.push({ id: 'ahead', label: s.ahead.label, why: JOB_WHY.ahead, run: s.ahead.run, usual: s.ahead.usual });
  if (s.part !== null) now.push({ id: s.part, label: PART_LABEL[s.part], why: s.pitch === 'around' ? 'A second look at the pitch, from the frames around this one.' : WHY[s.part], run: s.run, usual: USUAL[s.part], shownOn: s.pitch === 'around' && s.part === 'camera' ? 'pitch' : undefined });
  const early = s.step === 'moment' || s.step === 'pitch';
  const held = early ? 'Starts when you go on to Players' : s.missing === 'people' ? 'Starts when everyone has been found' : s.missing === 'feet' ? 'Starts when it is known where everyone stands' : null;
  const next: Next[] = !s.byItself ? [] : s.todo.map((p) => ({ id: p, label: PART_LABEL[p], why: WHY[p], usual: USUAL[p], when: s.held ? 'Not made yet' : p === 'moment' ? null : held }));
  if (s.bodiesQueued) next.push({ id: 'bodies', label: 'Rebuilding everyone in 3D', why: JOB_WHY.bodies, usual: s.bodiesUsual, when: null });
  const failed = s.failed.map((f) => ({ id: f.part, label: PART_LABEL[f.part], message: f.message }));
  const idle = now.length === 0 && !next.some((n) => n.when === null);
  const stopped = s.held && next.length > 0;
  if (idle && failed.length === 0 && !stopped) return null;
  return {
    now, next, failed, held: stopped && idle,
    verdict: idle && stopped ? { wait: false, title: 'Stopped', text: 'Nothing more starts by itself until you continue. You can go on without it, but who is in the air and how high the ball is may then not be known.' } : idle ? { wait: false, title: 'Nothing is running', text: 'You can go on without what did not work, or try it again.' } : verdictOf(s),
    leaving: idle ? null : s.pitch !== null
      ? 'You can look at other steps, but the pitch is only saved when you go on from here.'
      : next.length > 0
      ? 'You can move between the steps. If you leave this incident, what is running finishes and the rest starts when you come back.'
      : 'You can move between the steps, or leave this incident: it finishes by itself.',
  };
}

/** Seconds until all of it is done, one after another (null: not known, or it waits for the user). */
export function allLeft({ now, next }: Pick<Activity, 'now' | 'next'>, at: number): number | null {
  if (next.length === 0 || next.some((n) => n.when !== null)) return null;
  const left = [...now.map((d) => timeLeft(d.run, d.usual, at)), ...next.map((n) => n.usual)];
  return left.some((s) => s === null) ? null : left.reduce<number>((sum, s) => sum + s!, 0);
}
