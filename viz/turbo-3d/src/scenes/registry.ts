import { SCENE_META, SCENE_ORDER, type SceneId, type SceneMeta } from "./manifest";
import type { SceneFactory } from "./types";

const titles = Object.fromEntries(
  SCENE_ORDER.map((id) => [id, { tab: SCENE_META[id].tab, title: SCENE_META[id].title }]),
) as Record<SceneId, { tab: string; title: string }>;

const cache = new Map<SceneId, SceneFactory>();

export async function loadSceneFactory(id: SceneId): Promise<SceneFactory> {
  const hit = cache.get(id);
  if (hit) return hit;
  const f = await SCENE_META[id].loader();
  cache.set(id, f);
  return f;
}

export const SCENES: {
  order: readonly SceneId[];
  meta: Record<SceneId, SceneMeta>;
  titles: Record<SceneId, { tab: string; title: string }>;
  load: (id: SceneId) => Promise<SceneFactory>;
} = {
  order: SCENE_ORDER,
  meta: SCENE_META,
  titles,
  load: loadSceneFactory,
};
