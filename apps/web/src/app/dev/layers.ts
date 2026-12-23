/** What can be drawn over the footage and into the 3D besides what the app draws. */
export type LayerId =
  | 'detected' | 'grid' | 'residuals' | 'landmarks' | 'goals'
  | 'masks' | 'boxes' | 'below' | 'pose' | 'unsure' | 'feet' | 'reprojection' | 'confidence' | 'points'
  | 'framePitch' | 'tracks' | 'trackTeams' | 'trackFeet' | 'ballTrack' | 'candidates' | 'contact'
  | 'camera3d' | 'grid3d' | 'joints3d' | 'ground3d' | 'ballPath3d' | 'plane3d' | 'compare';

export interface Layer {
  readonly id: LayerId;
  readonly name: string;
  readonly tip: string;
}
export type LayerGroup = 'pitch' | 'people' | 'frames' | 'world';
export const LAYERS: Readonly<Record<LayerGroup, readonly Layer[]>> = {
  pitch: [
    { id: 'detected', name: 'Detected paint', tip: 'The straight pieces of paint that were found, and the paint no line of the pitch explains' },
    { id: 'residuals', name: 'How far off', tip: 'From each piece of found paint and each landmark to where the calibration puts it' },
    { id: 'landmarks', name: 'Landmarks', tip: 'Crosses: found by the network. Rings: where the calibration puts them' },
    { id: 'grid', name: 'Grid on the ground', tip: 'Lines of equal x and z, in metres' },
    { id: 'goals', name: 'Goal frames', tip: 'Posts and crossbars through the camera' },
  ],
  people: [
    { id: 'boxes', name: 'Detections with scores', tip: 'Every box, its class and its score' },
    { id: 'below', name: 'Below the threshold', tip: 'What was found too faintly to count, dashed' },
    { id: 'masks', name: 'Masks', tip: 'The outline of everyone, as the detector found it' },
    { id: 'pose', name: 'Body landmarks', tip: 'The 2D landmarks the bodies are fitted to. Orange: left. Blue: right' },
    { id: 'unsure', name: 'Unsure landmarks too', tip: 'The landmarks under the model’s own threshold, dashed' },
    { id: 'feet', name: 'Feet and ground positions', tip: 'Where each person meets the pitch. Green: both feet. Amber: one foot, the hips or the mask. Red: the box' },
    { id: 'reprojection', name: 'Bodies against landmarks', tip: 'Each joint of the 3D body drawn back into the frame (dot), and the landmark it should be on (ring)' },
    { id: 'confidence', name: 'How sure each joint is', tip: 'The joints of the bodies, by how sure the reconstruction is of them' },
    { id: 'points', name: 'Labelled points', tip: 'The points marked on this frame' },
  ],
  frames: [
    { id: 'framePitch', name: 'Pitch', tip: 'The pitch through each frame’s own camera' },
    { id: 'tracks', name: 'Tracked people', tip: 'Everyone followed, with their track’s number' },
    { id: 'trackTeams', name: 'Coloured by team', tip: 'Dashed: a close call' },
    { id: 'trackFeet', name: 'Ground positions', tip: 'Dashed while in the air' },
    { id: 'ballTrack', name: 'Ball and its path', tip: 'Solid: found in that frame. Dashed: followed, bridged or predicted' },
    { id: 'candidates', name: 'Every ball candidate', tip: 'All the detector found, with its score' },
    { id: 'contact', name: 'Contact evidence', tip: 'For the pass that is picked: the ball in every frame, and how far the foot or head is from it' },
  ],
  world: [
    { id: 'camera3d', name: 'Recording camera', tip: 'Where it stood, and the part of the pitch it sees' },
    { id: 'grid3d', name: '5 m grid', tip: 'On the ground, from the left goal line and the far touchline' },
    { id: 'joints3d', name: 'Joints', tip: 'Inside the bodies, by how sure each is' },
    { id: 'ground3d', name: 'Ground positions', tip: 'Where the feet were found to stand, and how far the body is from it' },
    { id: 'ballPath3d', name: 'Ball path', tip: 'As fitted through the frames around' },
    { id: 'plane3d', name: 'A plane to slide', tip: 'Only to look along: the offside line stays where it is' },
    { id: 'compare', name: 'Video over the 3D', tip: 'Through the exact camera and lens' },
  ],
};
