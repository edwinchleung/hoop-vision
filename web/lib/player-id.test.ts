import { describe, expect, it } from "vitest";

import { resolvePlayerId } from "@/lib/player-id";

describe("resolvePlayerId", () => {
  it("reuses a case-insensitive library name match", () => {
    expect(
      resolvePlayerId("  stephen   curry ", [
        { player_id: "curry", player_name: "Stephen Curry" },
      ]),
    ).toBe("curry");
  });

  it("slugs an unmatched player name", () => {
    expect(resolvePlayerId("Stephen Curry", [])).toBe("stephen-curry");
  });

  it("appends a collision suffix when the slug belongs to another name", () => {
    expect(
      resolvePlayerId("Stephen Curry", [
        { player_id: "stephen-curry", player_name: "Wardell Curry" },
        { player_id: "stephen-curry-2", player_name: "Another Curry" },
      ]),
    ).toBe("stephen-curry-3");
  });

  it("returns empty for a blank name", () => {
    expect(resolvePlayerId("   ", [])).toBe("");
  });
});
