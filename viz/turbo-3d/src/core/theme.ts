import * as THREE from "three";

export type ThemeName = "light" | "dark";

// Semantic roles.
//   teal    = active weights / executing tile / accepted tokens
//   ochre   = scale caps / L2 scratch buffer / modelled telemetry
//   crimson = pruned branches / rejected trials / quality regressions
export const ROLES = [
  "paper",
  "ink",
  "muted",
  "hair",
  "slab",
  "teal",
  "ochre",
  "crimson",
  "inkSoft",
] as const;
export type Role = (typeof ROLES)[number];
export const ROLE_INDEX: Record<Role, number> = Object.fromEntries(ROLES.map((r, i) => [r, i])) as Record<
  Role,
  number
>;

// Single source of truth for palette hex values (applied to :root CSS vars and Three.js materials).
// Light ochre #9a5219 passes WCAG AA (>= 5.6:1 on #faf7ef).
// Dark slab #3e394a creates deep architectural figure-ground separation from luminous teal/ochre/ink.
export const PALETTES: Record<ThemeName, Record<Role, string> & { panel: string; panelStrong: string }> = {
  light: {
    paper: "#faf7ef",
    ink: "#2d233a",
    muted: "#655d6d",
    hair: "#cbc5bc",
    slab: "#8b8391",
    teal: "#135a47",
    ochre: "#9a5219",
    crimson: "#942e2e",
    inkSoft: "#544a5c",
    panel: "rgba(250, 247, 239, 0.92)",
    panelStrong: "#faf7ef",
  },
  dark: {
    paper: "#19171f",
    ink: "#f2ece1",
    muted: "#aca4b2",
    hair: "#5a5369",
    slab: "#544e65",
    teal: "#5cd6b1",
    ochre: "#eba35c",
    crimson: "#eb7373",
    inkSoft: "#9a91a4",
    panel: "rgba(25, 23, 31, 0.92)",
    panelStrong: "#19171f",
  },
};

type Listener = (t: ThemeName) => void;

class ThemeManager {
  name: ThemeName = "light";
  private colors: Record<ThemeName, THREE.Color[]> = {
    light: ROLES.map((r) => new THREE.Color(PALETTES.light[r])),
    dark: ROLES.map((r) => new THREE.Color(PALETTES.dark[r])),
  };
  private listeners = new Set<Listener>();

  set(name: ThemeName) {
    const hasDoc = typeof document !== "undefined";
    if (name === this.name && (!hasDoc || document.documentElement.dataset.theme === name)) return;
    this.name = name;
    if (hasDoc) {
      const root = document.documentElement;
      root.dataset.theme = name;
      const p = PALETTES[name];
      root.style.setProperty("--paper", p.paper);
      root.style.setProperty("--ink", p.ink);
      root.style.setProperty("--muted", p.muted);
      root.style.setProperty("--hair", p.hair);
      root.style.setProperty("--slab", p.slab);
      root.style.setProperty("--teal", p.teal);
      root.style.setProperty("--ochre", p.ochre);
      root.style.setProperty("--crimson", p.crimson);
      root.style.setProperty("--ink-soft", p.inkSoft);
      root.style.setProperty("--panel", p.panel);
      root.style.setProperty("--panel-strong", p.panelStrong);
    }
    for (const l of this.listeners) l(name);
  }
  color(role: Role | number): THREE.Color {
    const i = typeof role === "number" ? role : ROLE_INDEX[role];
    return this.colors[this.name][i]!;
  }
  hex(role: Role): string {
    return PALETTES[this.name][role];
  }
  on(l: Listener) {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }
}

export const theme = new ThemeManager();
