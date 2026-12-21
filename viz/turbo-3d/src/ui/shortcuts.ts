import type { Engine } from "../core/engine";
import type { SceneHost } from "../core/host";
import type { Store } from "../core/state";
import { getPhase, PHASES } from "../data/phases";
import type { PhaseShell } from "./phaseShell";
import { SCENE_ORDER } from "../scenes/manifest";
import type { Hud } from "./hud";

const NON_TEXT_INPUT_TYPES = new Set([
  "range",
  "button",
  "checkbox",
  "radio",
  "submit",
  "reset",
  "color",
  "file",
]);

/** Returns true when keyboard events target an editable field where typing digits/letters must not fire scene shortcuts. */
export function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as {
    tagName?: string;
    isContentEditable?: boolean;
    type?: string;
    getAttribute?: (name: string) => string | null;
  };
  if (el.isContentEditable) return true;
  const tag = el.tagName?.toUpperCase();
  if (tag === "SELECT" || tag === "TEXTAREA") return true;
  if (tag === "INPUT") {
    const rawType = el.type || el.getAttribute?.("type") || "text";
    return !NON_TEXT_INPUT_TYPES.has(rawType.toLowerCase());
  }
  return false;
}

export interface GlobalKeyDeps {
  store: Store;
  host: SceneHost;
  hud: Hud;
  engine: Engine | null;
  phaseShell?: PhaseShell;
}

/** Creates the global window keydown handler while respecting text/numeric inputs, sliders, buttons, and radiogroups. */
export function createGlobalKeyHandler({ store, host, hud, engine, phaseShell }: GlobalKeyDeps) {
  let lastExplode = store.s.explode > 0.05 ? store.s.explode : 0.85;
  return (e: KeyboardEvent) => {
    if (hud.isHelpOpen()) {
      if (e.key === "Escape") {
        e.preventDefault();
        hud.toggleHelp(false);
      }
      return;
    }
    if (e.key === "Escape" && store.s.mode === "phase" && phaseShell?.isDrawerOpen()) {
      e.preventDefault();
      phaseShell.closeDrawer();
      return;
    }
    if (isEditableTarget(e.target)) {
      if (e.key === "Escape") {
        e.preventDefault();
        (e.target as { blur?: () => void } | null)?.blur?.();
        if (hud.hasOpenDrawer()) {
          hud.closeDrawers();
        } else {
          hud.closeDrawers();
          hud.inspect(null, true);
          engine?.pin(null);
          store.set({ pinKey: undefined });
        }
      }
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    const t = e.target as {
      tagName?: string;
      getAttribute?: (name: string) => string | null;
      closest?: (sel: string) => Element | null;
    } | null;
    const tag = t?.tagName?.toUpperCase();
    const role = t?.getAttribute?.("role");
    // Never hijack Space on interactive buttons/links/radios or Arrows on sliders/radiogroups
    const onBtn = !!t && (tag === "BUTTON" || tag === "A" || tag === "SUMMARY" || role === "radio");
    const onRange = !!t && tag === "INPUT";
    const inRadioGroup = !!t?.closest?.('[role="radiogroup"]');

    const s = store.s;
    if (e.key.toLowerCase() === "s") {
      store.setMode(s.mode === "phase" ? "sandbox" : "phase");
      return;
    }
    if (s.mode === "phase") {
      if (/^[1-6]$/.test(e.key)) return store.applyPhase(getPhase(Number(e.key)).id);
      if (e.key === "[" || e.key === "]") {
        const next = s.phase + (e.key === "]" ? 1 : -1);
        if (next >= 1 && next <= PHASES.length) store.applyPhase(getPhase(next).id);
        return;
      }
      if (e.key.toLowerCase() === "b") {
        return store.applyPhase(s.phase, s.phaseSide === "after" ? "before" : "after", s.phaseLens);
      }
      if (e.key === "0" || e.key.toLowerCase() === "g") return;
    }
    if (/^[0-6]$/.test(e.key)) {
      store.set({ scene: SCENE_ORDER[Number(e.key)], viewIdx: undefined, pinKey: undefined });
    } else if (e.key === "[") {
      hud.stepScene(-1);
    } else if (e.key === "]") {
      hud.stepScene(1);
    } else if (e.key === " " && !onBtn && !onRange) {
      e.preventDefault();
      const nextPlay = !s.playing;
      store.set({ playing: nextPlay, tMs: nextPlay ? undefined : host.t });
    } else if (e.key === "e" || e.key === "E") {
      if (s.explode > 0.05) {
        lastExplode = s.explode;
        store.set({ explode: 0 });
      } else store.set({ explode: lastExplode });
    } else if (e.key === "b" || e.key === "B") {
      store.set({ after: !s.after });
    } else if (e.key === "o" || e.key === "O") {
      store.set({ proj: s.proj === "persp" ? "ortho" : "persp" });
    } else if (e.key === "r" || e.key === "R") {
      hud.resetCamera();
    } else if (e.key === "t" || e.key === "T") {
      store.set({ theme: s.theme === "light" ? "dark" : "light" });
    } else if (e.key === "g" || e.key === "G") {
      hud.toggleStory();
    } else if (e.key === "h" || e.key === "H") {
      hud.toggleChrome();
    } else if (e.key === "?") {
      hud.toggleHelp();
    } else if (e.key === "Escape") {
      if (!hud.dismissTopOverlay()) {
        hud.inspect(null, true);
        engine?.pin(null);
        store.set({ pinKey: undefined });
      }
    } else if (e.key === "ArrowRight" && !onRange && !inRadioGroup) {
      hud.step(1);
    } else if (e.key === "ArrowLeft" && !onRange && !inRadioGroup) {
      hud.step(-1);
    }
  };
}
