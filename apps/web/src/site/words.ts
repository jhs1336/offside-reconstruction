/** What the website says when there is no backend to be had. */
import { whenText } from '../app/format';
import type { Standing, Why } from './door';

const dayText = (iso: string) => new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'long', timeZone: 'UTC' });

export function whyNot({ why, again }: Pick<Standing, 'why' | 'again'>): { readonly title: string; readonly text: string; readonly retry: boolean } {
  const known: Readonly<Record<Why, { title: string; text: string; retry: boolean }>> = {
    credit: {
      title: 'The website has used its graphics time for this month',
      text: `It is free, and runs on a free allowance. It works again ${again ? `from ${dayText(again)}` : 'next month'}. Until then you can look at your finished incidents and the demos, or use the app for Windows, which has no limits.`,
      retry: false,
    },
    time: {
      title: 'You have used your time for today',
      text: `You can go on ${again ? `after ${whenText(again)}` : 'tomorrow'}. What you made is saved in this browser, and your finished incidents still open to look at. The app for Windows has no limits.`,
      retry: false,
    },
    busy: { title: 'Every place is taken', text: 'The website works for a few people at a time. Try again in some minutes.', retry: true },
    broken: { title: 'The server could not be started', text: 'Try again in a moment.', retry: true },
  };
  return known[why ?? 'broken'];
}

export const leftText = ({ left, a_day }: Pick<Standing, 'left' | 'a_day'>): string =>
  left === 0 ? `You have checked ${a_day} new incidents today, which is all there is for one day. Those that are saved open as before.`
    : left === a_day ? `You can check ${a_day} new incidents a day.` : `You can check ${left} more ${left === 1 ? 'incident' : 'incidents'} today.`;
