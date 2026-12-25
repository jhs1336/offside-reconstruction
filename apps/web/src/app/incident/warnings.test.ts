// @vitest-environment node
import { expect, it } from 'vitest';
import { forUser } from './warnings';

it('leaves out what a user cannot follow or do anything about', () => {
  expect(forUser('pitch', [
    'Some of the markings the network recognised do not line up with the fit.', 'The visible markings only just pin the calibration down.', 'Only 3 pitch markings were recognised clearly.',
    'Add points up to 6 or more to enable outlier rejection.', 'Rejected as inconsistent with the other points: corner_top_left.', 'Something new.',
  ])).toEqual([]);
  expect(forUser('teams', ["1 goalkeeper without a team: a goalkeeper's kit matches neither team, so set it by hand."])).toEqual([]);
  expect(forUser('camera', ['46 frame(s) are followed from keyframes on one side only, so drift there is not checked.'])).toEqual([]);
  expect(forUser('ball', ['The picture cut to another view 3 times; the ball is not followed across a cut.'])).toEqual([]);
  expect(forUser('feet', ["The calibration has no camera: the feet's few centimetres of height are approximated from the image scale."])).toEqual([]);
});

it('says the rest plainly, with what to do', () => {
  expect(forUser('teams', ['The two kits found are much alike: perhaps only one team is in view, or the teams wear similar colours. Check the teams.'])).toEqual(['The two kits look much alike. Check who is in which team.']);
  expect(forUser('people', ['2 earlier role corrections could not be matched to the new detections and were dropped.'])).toEqual(['2 roles you set were lost when this was made again. Set them again in Players.']);
  expect(forUser('pitch', [
    'The fitted pitch misses your point for the left penalty spot by 14 px: the painted lines near it, or your other points, disagree with it. Check that point, or add points around it.',
    'The points cover 1% of the frame. Spread them out; the mapping is least reliable far from the marked points.',
    'Four points and lines fit any homography exactly, so errors cannot be measured. Add more to check the calibration.',
  ])).toEqual([
    'Your corner for the left penalty spot does not agree with the rest. Check it.',
    'What you placed is all close together. Add something in another part of the picture.',
    'What you placed is only just enough, so a mistake in it would not show. Add one more line or corner.',
  ]);
});
