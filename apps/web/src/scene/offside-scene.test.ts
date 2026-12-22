import { describe, expect, it } from 'vitest';
import { attackerMargin, correctedStatus, offsideInputs, offsideStatus, RESULT } from '../test/offside';
import { bandOf, boundaryFacts, planeDistances, planeLabel, systemBoundary } from './offside-scene';

const INPUTS = offsideInputs(1, false);
const shown = (selected: string | null, everyone = false, result = RESULT) =>
  planeDistances(INPUTS, result, selected, everyone).filter((d) => d.shown).map((d) => d.key);

describe('the offside plane in the scene', () => {
  it('measures from the deciding body point straight along the pitch', () => {
    const d = planeDistances(INPUTS, RESULT, null, false).find((x) => x.key === 'det_001')!;
    expect(d.from).toEqual([88.48, 1.7, 30]);
    expect(d.to).toEqual([88.4, 1.7, 30]);
    expect(d.text).toBe('+8 cm ±15 cm');
  });

  it('shows the most forward attacker, the chosen ones, whoever is picked, or everyone', () => {
    expect(shown(null)).toEqual(['det_001']);
    expect(shown(null, true)).toEqual(['det_001', 'det_000']);
    expect(shown('det_000')).toEqual(['det_000']);
    const chosen = { ...RESULT, attackers: [RESULT.attackers[0], attackerMargin('det_000', -3, { selected: true })] };
    expect(shown('det_001', false, chosen)).toEqual(['det_001', 'det_000']);
    // An opponent picked; never the one the plane goes through.
    expect(shown('det_003')).toEqual(['det_001', 'det_003']);
    expect(shown('det_002')).toEqual(['det_001']);
    expect(planeDistances(INPUTS, RESULT, 'det_003', false).find((d) => d.key === 'det_003')!.text).toBe('−310 cm');
  });

  it('has nothing without a boundary', () => {
    expect(planeDistances(INPUTS, { ...RESULT, line: null }, null, true)).toEqual([]);
    expect(planeDistances(null, null, null, true)).toEqual([]);
    expect(bandOf(null, null)).toBeNull();
    expect(boundaryFacts(offsideStatus({ result: null }))).toEqual([]);
  });

  it('names what sets the boundary, and when it is only a bound', () => {
    const line = RESULT.line!;
    expect(planeLabel(line, INPUTS)).toBe('Offside boundary · det_002, left foot');
    expect(planeLabel({ ...line, set_by: 'ball', key: null, complete: false }, INPUTS)).toBe('Offside boundary (at least) · the ball');
    expect(planeLabel(correctedStatus().result!.line!, INPUTS)).toBe('Offside boundary · placed by you');
  });

  it('keeps the system’s boundary beside a moved one', () => {
    expect(systemBoundary(offsideStatus())).toBeNull();
    expect(systemBoundary(correctedStatus())).toBe(88.4);
    // Something else corrected, the boundary where it was.
    expect(systemBoundary({ ...correctedStatus(), result: RESULT })).toBeNull();
    const facts = Object.fromEntries(boundaryFacts(correctedStatus()));
    expect(facts['Set by']).toBe('placed by you');
    expect(facts['Second-last opponent']).toBe('16.60 m from the goal line');
    expect(facts['System’s own']).toBe('x 88.40 m, det_002, left foot');
  });

  it('is as uncertain as the attacker shown', () => {
    expect(bandOf(RESULT, null)).toEqual({ key: 'det_001', range: 0.15 });
  });
});
