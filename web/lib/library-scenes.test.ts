import { describe, expect, it } from "vitest";

import type { EditableClipRange } from "@/lib/clip-ranges";
import { clipBelongsToScene, mergeSceneProposeRanges } from "@/lib/library-scenes";

const SCENE = { startFrame: 40, endFrame: 79 };

describe("clipBelongsToScene", () => {
  it("is inclusive on scene bounds", () => {
    expect(clipBelongsToScene(40, SCENE)).toBe(true);
    expect(clipBelongsToScene(79, SCENE)).toBe(true);
    expect(clipBelongsToScene(39, SCENE)).toBe(false);
    expect(clipBelongsToScene(80, SCENE)).toBe(false);
  });
});

describe("mergeSceneProposeRanges", () => {
  const existing: EditableClipRange[] = [
    {
      id: 1,
      startFrame: 0,
      endFrame: 10,
      click: null,
      jerseyNumber: "",
      teamColor: "",
    },
    {
      id: 5,
      startFrame: 50,
      endFrame: 55,
      click: { x: 1, y: 2, frame: 52 },
      jerseyNumber: "0",
      teamColor: "home",
    },
  ];

  it("replaces clips in the open scene and keeps others", () => {
    const merged = mergeSceneProposeRanges(
      existing,
      [
        { start_frame: 45, end_frame: 48 },
        { start_frame: 60, end_frame: 70 },
      ],
      SCENE,
    );
    expect(merged.map((range) => range.startFrame)).toEqual([0, 45, 60]);
    expect(merged[0]?.id).toBe(1);
    expect(merged[1]?.id).toBe(6);
    expect(merged[2]?.id).toBe(7);
    expect(merged.every((range) => range.click === null)).toBe(true);
  });

  it("returns only kept clips when proposals are empty", () => {
    const merged = mergeSceneProposeRanges(existing, [], SCENE);
    expect(merged).toEqual([existing[0]]);
  });

  it("merges against the job scene span, not a different selected scene", () => {
    const sceneA = { startFrame: 0, endFrame: 99 };
    const sceneB = { startFrame: 100, endFrame: 199 };
    const clipInSceneB: EditableClipRange = {
      id: 2,
      startFrame: 120,
      endFrame: 130,
      click: null,
      jerseyNumber: "",
      teamColor: "",
    };
    const proposed = [{ start_frame: 10, end_frame: 20 }];

    const mergedForJobSceneA = mergeSceneProposeRanges(
      [clipInSceneB],
      proposed,
      sceneA,
    );
    expect(mergedForJobSceneA.map((range) => range.startFrame)).toEqual([
      10, 120,
    ]);

    const mergedIfWrongSceneSelected = mergeSceneProposeRanges(
      [clipInSceneB],
      proposed,
      sceneB,
    );
    expect(mergedIfWrongSceneSelected.map((range) => range.startFrame)).toEqual([
      10,
    ]);
  });
});
