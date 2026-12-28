import { z } from "zod";

export const StatusSchema = z.object({
  fixture: z.boolean(),
  device: z.string(),
  data_root: z.string(),
  model_root: z.string(),
  pipeline_version: z.string(),
  schema_version: z.number(),
  models: z.object({
    players: z.boolean(),
    ball: z.boolean(),
    pose: z.boolean(),
  }),
  library: z.boolean(),
});

export type StatusPayload = z.infer<typeof StatusSchema>;