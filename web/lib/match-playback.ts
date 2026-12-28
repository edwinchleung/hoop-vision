import type { Keypoints2D } from "@/lib/pose-canvas";

/** True when the match pane should render skeleton playback (never the user joints). */
export function canDrawMatchPose(
  matchPosePlaceholder: boolean,
  matchKeypoints: Keypoints2D | null | undefined,
  matchScores: number[][] | null | undefined,
): boolean {
  if (matchPosePlaceholder) {
    return false;
  }
  if (!matchKeypoints?.length || !matchScores?.length) {
    return false;
  }
  return true;
}

/** Guard against accidentally feeding user playback arrays into the match pane. */
export function matchArraysDifferFromUser(
  userKeypoints: Keypoints2D,
  matchKeypoints: Keypoints2D,
): boolean {
  if (userKeypoints.length !== matchKeypoints.length) {
    return true;
  }
  for (let frame = 0; frame < userKeypoints.length; frame += 1) {
    const userFrame = userKeypoints[frame];
    const matchFrame = matchKeypoints[frame];
    if (!userFrame || !matchFrame || userFrame.length !== matchFrame.length) {
      return true;
    }
    for (let joint = 0; joint < userFrame.length; joint += 1) {
      const userJoint = userFrame[joint];
      const matchJoint = matchFrame[joint];
      if (
        userJoint[0] !== matchJoint[0] ||
        userJoint[1] !== matchJoint[1]
      ) {
        return true;
      }
    }
  }
  return false;
}