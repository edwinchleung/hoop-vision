import { describe, expect, it } from "vitest";

import { cn } from "@/lib/cn";

describe("cn", () => {
  it("merges tailwind classes with later wins", () => {
    expect(cn("px-2", "px-4", "text-sm", false && "hidden")).toBe("px-4 text-sm");
  });
});