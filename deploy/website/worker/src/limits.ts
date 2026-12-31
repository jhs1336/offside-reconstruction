/** What a visitor may use, and what all of them together (`wrangler.jsonc`). */
export interface Limits {
  readonly INCIDENTS_A_DAY: number;
  readonly INCIDENTS_A_DAY_BY_ADDRESS: number;
  readonly MINUTES_A_DAY: number;
  readonly MINUTES_A_DAY_BY_ADDRESS: number;
  readonly MOST_VISITORS: number;
  readonly MOST_VISITORS_BY_ADDRESS: number;
  readonly IDLE_S: number;
  readonly CREDIT_DOLLARS: number;
  readonly LEAVE_DOLLARS: number;
  readonly DOLLARS_A_SECOND: number;
}

/**
 * Why no backend is started: `credit` (the month's is used up), `time` (this
 * visitor's minutes for today are), `busy` (every place is taken), or
 * `broken` (Modal did not give one).
 */
export type Why = 'credit' | 'time' | 'busy' | 'broken';

/** How things stand, as the interface asks before it starts anything. */
export interface Standing {
  /** A backend can be started, or runs already. */
  readonly open: boolean;
  readonly why: Why | null;
  /** When that is over, where it is known. */
  readonly again: string | null;
  /** New incidents left today, of how many. */
  readonly left: number;
  readonly a_day: number;
  /** This visitor's backend is there. */
  readonly running: boolean;
  /** Seconds since it was started: one that has been there for long and does not answer is not starting, but lost. */
  readonly age_s: number | null;
  /** Seconds without a request after which it is gone. */
  readonly idle_s: number;
}
