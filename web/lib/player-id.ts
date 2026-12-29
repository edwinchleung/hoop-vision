export type LibraryPlayerRef = {
  player_id: string;
  player_name: string;
};

function normalizePlayerName(playerName: string): string {
  return playerName.trim().split(/\s+/).join(" ").toLocaleLowerCase();
}

function slugPlayerName(playerName: string): string {
  const withoutMarks = playerName.normalize("NFKD").replace(/\p{M}/gu, "");
  return withoutMarks
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Reuse a library name match, otherwise slug the name with a collision suffix. */
export function resolvePlayerId(
  playerName: string,
  existingPlayers: readonly LibraryPlayerRef[],
): string {
  if (playerName.trim() === "") {
    return "";
  }
  const nameKey = normalizePlayerName(playerName);
  const takenIds = new Set<string>();
  for (const player of existingPlayers) {
    takenIds.add(player.player_id);
    if (normalizePlayerName(player.player_name) === nameKey) {
      return player.player_id;
    }
  }
  const slug = slugPlayerName(playerName);
  if (slug === "") {
    return "";
  }
  let candidate = slug;
  let suffix = 2;
  while (takenIds.has(candidate)) {
    candidate = `${slug}-${suffix}`;
    suffix += 1;
  }
  return candidate;
}
