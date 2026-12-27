/**
 * How good the reconstruction is, part by part and as a whole, and whether
 * there is enough to go on at all, as the backend judges the saved records
 * (`api/quality`). Not how likely anyone is offside: that is their answer and its ±.
 */
import { requestJson } from '../../video/api';
import type { StageId } from './plan';

export type Level = 'good' | 'fair' | 'poor' | 'insufficient';
export type QualityStage = StageId | 'answer';
/** One thing that decides how good a part is. */
export interface Factor {
  readonly code: string;
  /** 0 to 1. */
  readonly score: number;
  /** Whether the score was measured on annotated footage, or chosen. */
  readonly basis: 'measured' | 'partly' | 'assumed';
  /** In words, naming people by their keys. */
  readonly text: string;
  readonly key: string | null;
}
export interface StageQuality {
  readonly stage: QualityStage;
  /** 0 to 100: its weakest factor's (null: it has not been made). */
  readonly score: number | null;
  readonly level: Level | null;
  /** The answer rests on it here. */
  readonly matters: boolean;
  /** The weakest first. */
  readonly factors: readonly Factor[];
}
export interface QualityReason {
  readonly stage: QualityStage;
  readonly code: string;
  readonly text: string;
  readonly key: string | null;
}
/** What the score lost to one part. */
export interface Loss {
  readonly stage: QualityStage;
  /** Of everything it lost. */
  readonly share: number;
  readonly code: string;
  readonly text: string;
  readonly key: string | null;
}
/** Something in real doubt that the user can see for themselves. */
export interface Check {
  readonly what: 'pitch' | 'ball' | 'person' | 'everyone' | 'unseen';
  readonly key: string | null;
  /** What they would say is so. */
  readonly text: string;
  /** The ± is smaller once they have. Otherwise it only settles the question. */
  readonly narrows: boolean;
  /** At least the score once they have (`raises` only). */
  readonly score?: number | null;
}
export interface Quality {
  readonly incident_id: string;
  /** Whose answer the `checks` are about; the rest is the same for everyone. */
  readonly about: string | null;
  /** `limited`: something it rests on is weak, so only what is far from the line can be told. */
  readonly verdict: 'enough' | 'limited' | 'insufficient';
  /** From everything the line rests on, each part by what it does there (null: there is no line). */
  readonly score: number | null;
  readonly level: Level | null;
  /** The two it is made of: how small the error is at the line, and how likely nothing is simply wrong. */
  readonly exact?: number | null;
  readonly sound?: number | null;
  /** Why there is not enough, or what the reconstruction is weakest in. */
  readonly reasons: readonly QualityReason[];
  /** The most first. */
  readonly losses?: readonly Loss[];
  /** The most doubtful first. */
  readonly checks?: readonly Check[];
  /** What could be confirmed to raise the score, however sure it is: what raises it most first. */
  readonly raises?: readonly Check[];
  readonly stages: readonly StageQuality[];
}

export const getQuality = (incidentId: string, about: string | null, signal?: AbortSignal) =>
  requestJson<Quality>(`/api/incidents/${encodeURIComponent(incidentId)}/quality${about === null ? '' : `?about=${encodeURIComponent(about)}`}`, { signal });

export const qualityOf = (quality: Quality | null, stage: QualityStage): StageQuality | null => quality?.stages.find((s) => s.stage === stage) ?? null;
/** The weaker of some parts that are one to the user. */
export function weakest(quality: Quality | null, ...stages: readonly QualityStage[]): StageQuality | null {
  const made = stages.map((s) => qualityOf(quality, s)).filter((s): s is StageQuality => s !== null && s.score !== null);
  return made.length === 0 ? null : made.reduce((a, b) => (b.score! < a.score! ? b : a));
}
