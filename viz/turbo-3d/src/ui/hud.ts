import type { InspectInfo } from "../core/boxfield";
import type { Engine } from "../core/engine";
import type { SceneHost } from "../core/host";
import { toHashString, type Key, type State, type Store } from "../core/state";
import { MODEL, WORKLOADS } from "../data/facts";
import { PRESETS, PRESET_ORDER, diffConfigKeys, type AttnPrec, type L2023, type PresetId, type Shortlist } from "../data/presets";
import { CONTROL_SCHEMAS } from "../data/profiles";
import { effectiveBenchmarkMeta, formatActiveKernels, projPrecTag } from "../data/roundModel";
import { STEP_NAMES, layerFormat, moeProjectionAt, moeTileStateAt, stepAt } from "../data/telemetry";
import { STORY_CHAPTERS, type StoryChapter } from "../data/walkthrough";
import { SCENE_META, SCENE_ORDER, type RelevantControl, type SceneId } from "../scenes/manifest";
import type { SceneModule, SceneOption } from "../scenes/types";

const h = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  html = "",
): HTMLElementTagNameMap[K] => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (html) el.innerHTML = html;
  return el;
};

const TAG: Record<string, string> = {
  measured: "measured",
  derived: "derived",
  modelled: "modelled",
  request: "brief",
  unknown: "unmeasured",
};

const REL_NOTE: Record<RelevantControl, string> = {
  after: "Toggles before/after kernel comparison",
  R: "Changes speculative width R (routes = 8R)",
  workload: "Changes routing coherence across experts",
  dcut: "Changes D-Cut cumulative threshold τ",
  attn: "Changes attention & head bit precision",
  shortlist: "Changes drafter vocabulary shortlist",
  l2023: "Changes layers 20–23 format (MXFP8/NVFP4)",
};

interface Seg<T extends string> {
  el: HTMLElement;
  set(v: T): void;
}

export function seg<T extends string>(
  label: string,
  opts: readonly { v: T; label: string; title?: string; hint?: string }[],
  on: (v: T) => void,
): Seg<T> {
  const el = h("div", { class: "seg", role: "radiogroup", "aria-label": label });
  const btns = opts.map((o, idx) => {
    const b = h(
      "button",
      {
        type: "button",
        role: "radio",
        "data-v": o.v,
        title: o.hint ?? o.title ?? o.label,
        tabindex: idx === 0 ? "0" : "-1",
      },
    );
    b.textContent = o.label;
    b.addEventListener("click", () => on(o.v));
    b.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
      e.preventDefault();
      e.stopPropagation();
      const nextIdx =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? btns.length - 1
            : (idx + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length;
      const nextBtn = btns[nextIdx]!;
      nextBtn.focus();
      on(nextBtn.dataset.v as T);
    });
    el.appendChild(b);
    return b;
  });

  return {
    el,
    set(v: T) {
      let anyChecked = false;
      for (const b of btns) {
        const onNow = b.dataset.v === v;
        if (onNow) anyChecked = true;
        b.classList.toggle("on", onNow);
        b.setAttribute("aria-checked", String(onNow));
        b.tabIndex = onNow ? 0 : -1;
      }
      if (!anyChecked && btns[0]) btns[0].tabIndex = 0;
    },
  };
}

const SAFE_INLINE_TAG_RE = /^<\/?(?:b|sub|sup|span|kbd|code|em|strong|br)(?:\s+class="[^"]*")?\s*\/?>$/i;

/** Escape literal angle brackets (such as C++ template args `run_tile<V≤4>`) while preserving safe inline HTML formatting. */
export function sanitizeInspectorInlineHtml(raw: string): string {
  return raw
    .replace(/<[^<>]*>/g, (m) => (SAFE_INLINE_TAG_RE.test(m) ? m : m.replace(/</g, "&lt;").replace(/>/g, "&gt;")))
    .replace(/<(?![/?]?(?:b|sub|sup|span|kbd|code|em|strong|br)(?:[\s>]|$))/gi, "&lt;");
}

/** Construct escaped inspector markup safely before assigning `innerHTML`. */
export function buildInspectorMarkup(show: InspectInfo, isPinned: boolean): string {
  return (
    `<div class="insp-head"><div class="it">${sanitizeInspectorInlineHtml(show.title)}</div>${
      isPinned ? `<button type="button" class="insp-close" aria-label="Unpin inspector">×</button>` : ""
    }</div>` +
    `<table>${show.rows
      .map(([k, v]) => `<tr><th>${sanitizeInspectorInlineHtml(k)}</th><td>${sanitizeInspectorInlineHtml(v)}</td></tr>`)
      .join("")}</table>` +
    (show.eq ? `<div class="eq">${show.eq}</div>` : "") +
    (show.note ? `<div class="m">${sanitizeInspectorInlineHtml(show.note)}</div>` : "") +
    (show.actions?.length
      ? `<div class="insp-actions">${show.actions
          .map((a, i) => `<button type="button" data-iact="${i}">${sanitizeInspectorInlineHtml(a.label)}</button>`)
          .join("")}</div>`
      : "") +
    (isPinned ? `<div class="m" style="margin-top:4px">Pinned · <kbd>Esc</kbd> or empty click to release</div>` : "")
  );
}

let uid = 0;
const nextId = (prefix: string) => `${prefix}-${++uid}`;

export class Hud {
  private appRoot: HTMLElement;
  private tabs: HTMLButtonElement[] = [];
  private presetRows = new Map<string, HTMLButtonElement>();
  private presetSessionEl!: HTMLElement;
  private presetKernelsEl!: HTMLElement;
  private cap: HTMLElement;
  private capBody: HTMLElement;
  private capOpts: HTMLElement;
  private capOptSegs: { key: string; def: string; opt: SceneOption; seg: Seg<string>; noteEl: HTMLElement | null }[] = [];
  private capViews: HTMLElement;
  private capViewBtns: HTMLButtonElement[] = [];
  private capObjs: HTMLElement;
  private capNavPrev!: HTMLButtonElement;
  private capNavNext!: HTMLButtonElement;
  private capFoldBtn!: HTMLButtonElement;
  private capDrawerBtn!: HTMLButtonElement;
  private railDrawerBtn!: HTMLButtonElement;
  private storyBtn!: HTMLButtonElement;
  private storyBar!: HTMLElement;
  private storyKEl!: HTMLElement;
  private storyTitleEl!: HTMLElement;
  private storyTakeawayEl!: HTMLElement;
  private storyIdx = -1;
  private hideChromeBtn!: HTMLButtonElement;
  private shareBtn!: HTMLButtonElement;
  private resetBtn!: HTMLButtonElement;
  private helpReturnFocus: HTMLElement | null = null;
  private backdrop: HTMLElement;
  private inspEl: HTMLElement;
  private eqBar: HTMLElement;
  private eqLbl!: HTMLElement;
  private eqMath!: HTMLElement;
  private teleEl: HTMLElement;
  private teleSlots: { btn: HTMLButtonElement; topEl: HTMLElement; valEl: HTMLElement; botEl: HTMLElement }[] = [];
  private popoverEl: HTMLElement;
  private popTitleEl!: HTMLElement;
  private popBodyEl!: HTMLElement;
  private popCloseBtn!: HTMLButtonElement;
  private popoverReturnFocus: HTMLElement | null = null;
  private openPopoverIdx: number | null = null;
  private helpModal: HTMLElement;
  private liveAnnouncer: HTMLElement;
  private fallbackEl: HTMLElement;

  private pinned: InspectInfo | null = null;
  private hovered: InspectInfo | null = null;
  private explode!: HTMLInputElement;
  private explodeVal!: HTMLElement;
  private rInput!: HTMLInputElement;
  private rVal!: HTMLElement;
  private segs = {} as {
    after: Seg<string>;
    proj: Seg<string>;
    theme: Seg<string>;
    workload: Seg<string>;
    dcut: Seg<string>;
    attn: Seg<string>;
    shortlist: Seg<string>;
    l2023: Seg<string>;
    speed: Seg<string>;
  };
  private railRows = new Map<RelevantControl, HTMLElement>();
  private railNotes = new Map<RelevantControl, HTMLElement>();
  private railDiffDots = new Map<keyof typeof CONTROL_SCHEMAS, HTMLElement>();
  private playBtn!: HTMLButtonElement;
  private scrub!: HTMLInputElement;
  private tRead!: HTMLElement;
  private stepRead!: HTMLElement;
  private overview!: HTMLElement;
  private ovWin!: HTMLElement;
  private ovHead!: HTMLElement;
  private perf!: HTMLElement;
  private scrubbing = false;
  private rail: HTMLElement;
  private lastSceneId: SceneId | null = null;

  // Frame diff cache to prevent redundant 60Hz DOM writes
  private lastPerfUpdate = 0;
  private lastScrub = "";
  private lastStepTxt = "";
  private lastTReadTxt = "";
  private lastOvPct = "";
  private lastEqHtml = "";
  private lastEqLbl = "";
  private lastPinClockKey = "";
  private lastHoverClockKey = "";
  private lastObjStepKey = "";
  private lastInspMarkup = "";
  private cleanups: (() => void)[] = [];

  constructor(
    root: HTMLElement,
    private store: Store,
    private host: SceneHost,
    private engine: Engine | null,
    titles: Record<SceneId, { tab: string; title: string }>,
  ) {
    this.appRoot = root;
    this.liveAnnouncer = h("div", { class: "sr-only", "aria-live": "polite", "aria-atomic": "true" });
    root.appendChild(this.liveAnnouncer);

    this.fallbackEl = h("div", { class: "gl-fallback hidden" });
    this.fallbackEl.style.display = "none";
    root.appendChild(this.fallbackEl);

    this.backdrop = h("div", { class: "drawer-backdrop" });
    this.backdrop.addEventListener("click", () => this.closeDrawers());
    root.appendChild(this.backdrop);

    // ── Header
    const top = h("header", { class: "top" });
    top.appendChild(
      h(
        "div",
        { class: "ttl" },
        `<span class="t">Inkling-2-Mini + DFlash 2 on an M3 Max</span><span class="m">Paired 29 Nov: 107.84 → 113.05 tok/s (+4.83%) · Part I Stock 30.20</span>`,
      ),
    );
    const nav = h("nav", { class: "tabs", "aria-label": "Scenes" });
    SCENE_ORDER.forEach((id, i) => {
      const b = h("button", { type: "button", "data-scene": id, title: `${titles[id].title} (key ${i})` });
      b.innerHTML = `<span class="k">${i}</span>${titles[id].tab}`;
      b.addEventListener("click", () => store.set({ scene: id, viewIdx: undefined, pinKey: undefined }));
      nav.appendChild(b);
      this.tabs.push(b);
    });
    top.appendChild(nav);

    const actions = h("div", { class: "top-actions" });
    const back = h("button", {
      type: "button", class: "icon-btn phase-back-btn", "data-mode-switch": "phase",
      title: "Return to 6-phase guided view (S)",
    }, "← Phases");
    back.addEventListener("click", () => {
      this.stopStory();
      store.setMode("phase");
    });
    actions.appendChild(back);
    this.capDrawerBtn = h("button", { type: "button", class: "icon-btn capbtn", "aria-expanded": "false" }, "Notes");
    this.capDrawerBtn.addEventListener("click", () => this.toggleDrawer("cap"));
    this.railDrawerBtn = h("button", { type: "button", class: "icon-btn railbtn", "aria-expanded": "false" }, "Controls");
    this.railDrawerBtn.addEventListener("click", () => this.toggleDrawer("rail"));
    this.storyBtn = h(
      "button",
      { type: "button", class: "icon-btn", title: "11-step walkthrough: tokens, fused kernels & all iterations (G)", "aria-pressed": "false" },
      "Guide · 11",
    );
    this.storyBtn.addEventListener("click", () => this.toggleStory());
    this.shareBtn = h("button", { type: "button", class: "icon-btn", title: "Copy deep link with view & settings" }, "Share");
    this.shareBtn.addEventListener("click", () => this.copyShareLink());
    this.hideChromeBtn = h("button", { type: "button", class: "icon-btn", title: "Hide or show side panels (H)" }, "Hide HUD");
    this.hideChromeBtn.addEventListener("click", () => this.toggleChrome());
    const helpBtn = h("button", { type: "button", class: "icon-btn", title: "Keyboard shortcuts (?)", "aria-label": "Keyboard shortcuts" }, "?");
    helpBtn.addEventListener("click", () => this.toggleHelp(true));
    actions.append(this.capDrawerBtn, this.railDrawerBtn, this.storyBtn, this.shareBtn, this.hideChromeBtn, helpBtn);
    top.appendChild(actions);
    root.appendChild(top);

    // ── Caption (left)
    this.cap = h("aside", { class: "cap", "aria-label": "Scene explanation" });
    this.capFoldBtn = h("button", { type: "button", class: "capfold", title: "Collapse notes", "aria-label": "Collapse notes", "aria-expanded": "true" }, "–");
    this.capFoldBtn.addEventListener("click", () => {
      const folded = this.cap.classList.toggle("folded");
      const label = folded ? "Expand notes" : "Collapse notes";
      this.capFoldBtn.textContent = folded ? "+" : "–";
      this.capFoldBtn.setAttribute("aria-expanded", String(!folded));
      this.capFoldBtn.setAttribute("aria-label", label);
      this.capFoldBtn.title = label;
      this.host.invalidateBlockers();
    });
    this.cap.appendChild(this.capFoldBtn);

    this.storyBar = h("div", { class: "story-bar hidden", role: "region", "aria-label": "Guided story mode" });
    const sHead = h("div", { class: "story-head" });
    this.storyKEl = h("span", { class: "story-k" });
    const sExit = h("button", { type: "button", class: "icon-btn", "data-story": "exit", "aria-label": "Exit guided story" }, "Exit");
    sHead.append(this.storyKEl, sExit);
    this.storyTitleEl = h("div", { class: "story-title" });
    this.storyTakeawayEl = h("p", { class: "story-takeaway" });
    const sBtns = h("div", { class: "story-btns" });
    const sPrev = h("button", { type: "button", "data-story": "prev" }, "← Back");
    const sNext = h("button", { type: "button", "data-story": "next" }, "Next →");
    sBtns.append(sPrev, sNext);
    this.storyBar.append(sHead, this.storyTitleEl, this.storyTakeawayEl, sBtns);
    this.storyBar.addEventListener("click", (e) => {
      const btn = (e.target as HTMLElement).closest("button[data-story]") as HTMLElement | null;
      if (!btn) return;
      const act = btn.dataset.story;
      if (act === "prev") this.stepStory(-1);
      else if (act === "next") this.stepStory(1);
      else if (act === "exit") this.stopStory();
    });

    this.capBody = h("div", { class: "capbody" });
    this.capBody.addEventListener("click", (e) => {
      const btn = (e.target as HTMLElement).closest(
        "button[data-set-attn], button[data-set-l2023], button[data-set-opt], button[data-start-story], button[data-jump-scene]",
      ) as HTMLElement | null;
      if (!btn) return;
      if (btn.dataset.startStory !== undefined) {
        this.startStory(Number(btn.dataset.startStory) || 0);
        return;
      }
      if (btn.dataset.jumpScene) {
        if (this.storyIdx >= 0) this.stopStory();
        if (btn.dataset.jumpPreset) this.store.applyPreset(btn.dataset.jumpPreset as PresetId);
        const patch: Partial<State> = {
          scene: btn.dataset.jumpScene as SceneId,
          viewIdx: btn.dataset.jumpView !== undefined ? Number(btn.dataset.jumpView) || 0 : 0,
          opts: {},
        };
        if (btn.dataset.jumpAttn) patch.attn = btn.dataset.jumpAttn as AttnPrec;
        if (btn.dataset.jumpShortlist) patch.shortlist = btn.dataset.jumpShortlist as Shortlist;
        if (btn.dataset.jumpOpt) {
          const sep = btn.dataset.jumpOpt.indexOf(":");
          if (sep > 0) {
            const k = btn.dataset.jumpOpt.slice(0, sep);
            const v = btn.dataset.jumpOpt.slice(sep + 1);
            patch.opts = { [k]: v };
          }
        }
        this.store.set(patch);
        return;
      }
      if (btn.dataset.setAttn) {
        this.store.set({ attn: btn.dataset.setAttn as AttnPrec, after: true });
      } else if (btn.dataset.setL2023) {
        if (this.store.s.scene === "quant-ceiling") {
          this.store.applyPreset(btn.dataset.setL2023 === "nvfp4" ? "exp12" : "exp12-mxfp8");
        } else {
          this.store.set({ l2023: btn.dataset.setL2023 as L2023, after: true });
        }
      } else if (btn.dataset.setOpt) {
        const sep = btn.dataset.setOpt.indexOf(":");
        if (sep > 0) {
          const k = btn.dataset.setOpt.slice(0, sep);
          const v = btn.dataset.setOpt.slice(sep + 1);
          this.store.set({ opts: { ...this.store.s.opts, [k]: v } });
        }
      }
    });

    this.capOpts = h("div", { class: "capopts" });
    this.capViews = h("div", { class: "capviews" });
    this.capObjs = h("details", { class: "capobjs" });

    const capNav = h("div", { class: "capnav" });
    this.capNavPrev = h("button", { type: "button", title: "Previous scene ([)" }, "← Prev");
    this.capNavNext = h("button", { type: "button", title: "Next scene (])" }, "Next →");
    this.capNavPrev.addEventListener("click", () => this.stepScene(-1));
    this.capNavNext.addEventListener("click", () => this.stepScene(1));
    capNav.append(this.capNavPrev, this.capNavNext);

    this.cap.append(this.storyBar, this.capBody, this.capOpts, this.capViews, this.capObjs, capNav);
    root.appendChild(this.cap);

    // ── Rail (right)
    this.rail = h("aside", { class: "rail", "aria-label": "Model & experiment controls" });
    this.buildRail();
    root.appendChild(this.rail);

    // ── Live Synchronized Equation Bar
    this.eqBar = h("div", { class: "eqbar empty", "aria-live": "off" });
    this.eqLbl = h("span", { class: "eqbar-lbl" });
    this.eqMath = h("span", { class: "eqbar-math", tabindex: "0", role: "region", "aria-label": "Active kernel equation" });
    this.eqMath.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return;
      const max = this.eqMath.scrollWidth - this.eqMath.clientWidth;
      if (max <= 0) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Home") this.eqMath.scrollLeft = 0;
      else if (e.key === "End") this.eqMath.scrollLeft = max;
      else this.eqMath.scrollLeft = Math.max(0, Math.min(max, this.eqMath.scrollLeft + (e.key === "ArrowRight" ? 48 : -48)));
    });
    this.eqBar.append(this.eqLbl, this.eqMath);
    root.appendChild(this.eqBar);

    // ── Inspector
    this.inspEl = h("div", { class: "insp empty", role: "region", "aria-label": "Tensor inspector" });
    this.inspEl.addEventListener("click", (e) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (target.closest(".insp-close")) {
        this.engine?.pin(null);
        this.inspect(null, true);
        return;
      }
      const actBtn = target.closest<HTMLButtonElement>("button[data-iact]");
      if (actBtn) {
        const idx = Number(actBtn.dataset.iact);
        const activeInfo = this.hovered ?? this.pinned;
        activeInfo?.actions?.[idx]?.onClick();
      }
    });
    root.appendChild(this.inspEl);

    // ── Bottom dock
    const bottom = h("footer", { class: "bottom" });
    bottom.appendChild(this.buildPlayback());
    this.teleEl = h("div", { class: "tele", role: "region", "aria-label": "Live telemetry" });
    bottom.appendChild(this.teleEl);
    root.appendChild(bottom);

    // ── Popover & Shortcut Help modal
    this.popoverEl = h("div", { class: "popover hidden", role: "dialog", "aria-label": "Metric provenance" });
    const popHead = h("div", { class: "popover-head" });
    this.popTitleEl = h("span", { class: "popover-title" });
    this.popCloseBtn = h(
      "button",
      { type: "button", class: "icon-btn", id: "pop-close", "aria-label": "Close metric note" },
      "×",
    );
    this.popCloseBtn.addEventListener("click", () => this.closePopover(true));
    popHead.append(this.popTitleEl, this.popCloseBtn);
    this.popBodyEl = h("div", { class: "m popover-body" });
    this.popoverEl.append(popHead, this.popBodyEl);
    root.appendChild(this.popoverEl);

    this.helpModal = this.buildHelpModal();
    root.appendChild(this.helpModal);

    // Global window release for scrubbers (fixes sticky scrubber & persists timeline stop!)
    const onPtrUp = () => {
      if (!this.scrubbing) return;
      this.scrubbing = false;
      this.store.set({ playing: false, tMs: this.host.t });
    };
    window.addEventListener("pointerup", onPtrUp);
    window.addEventListener("pointercancel", onPtrUp);
    this.cleanups.push(
      () => window.removeEventListener("pointerup", onPtrUp),
      () => window.removeEventListener("pointercancel", onPtrUp),
    );

    store.subscribe((s, ch) => this.onState(s, ch));
  }

  private buildHelpModal(): HTMLElement {
    const back = h("div", { class: "modal-backdrop hidden", role: "dialog", "aria-modal": "true", "aria-label": "Keyboard shortcuts" });
    const modal = h("div", { class: "modal" });
    modal.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <h2>Keyboard shortcuts & controls</h2>
        <button type="button" class="icon-btn" id="help-close" aria-label="Close shortcuts">×</button>
      </div>
      <table><tbody>
        <tr><td><kbd>S</kbd></td><td>Switch between Guided Phases and Full Sandbox</td></tr>
        <tr><td colspan="2"><b>Phase Mode</b></td></tr>
        <tr><td><kbd>1</kbd>–<kbd>6</kbd></td><td>Select a phase</td></tr>
        <tr><td><kbd>[</kbd> / <kbd>]</kbd></td><td>Previous / next phase</td></tr>
        <tr><td><kbd>B</kbd></td><td>Compare Before and After with the same camera</td></tr>
        <tr><td colspan="2"><b>Sandbox Mode</b></td></tr>
        <tr><td><kbd>0</kbd>–<kbd>6</kbd></td><td>Switch between Pipeline and the 6 kernel deep dives</td></tr>
        <tr><td><kbd>[</kbd> / <kbd>]</kbd></td><td>Previous / next scene</td></tr>
        <tr><td><kbd>B</kbd></td><td>Toggle Before / After optimization comparison</td></tr>
        <tr><td><kbd>G</kbd></td><td>Toggle 11-chapter Guided Walkthrough (tokens, kernels &amp; iterations)</td></tr>
        <tr><td colspan="2"><b>Both modes</b></td></tr>
        <tr><td><kbd>Space</kbd></td><td>Play or pause timeline (when not focused on a button or slider)</td></tr>
        <tr><td><kbd>←</kbd> / <kbd>→</kbd></td><td>Step through kernel stages / timeline events</td></tr>
        <tr><td><kbd>E</kbd></td><td>Toggle 3D cube explosion</td></tr>
        <tr><td><kbd>O</kbd></td><td>Toggle Perspective / Isometric (orthographic) camera</td></tr>
        <tr><td><kbd>R</kbd></td><td>Reset camera to scene overview</td></tr>
        <tr><td><kbd>T</kbd></td><td>Toggle Light / Dark theme</td></tr>
        <tr><td><kbd>H</kbd></td><td>Hide / show side panels</td></tr>
        <tr><td><kbd>Esc</kbd></td><td>Unpin inspector or close drawer / modal</td></tr>
      </tbody></table>
      <h3 class="modal-sub">Glossary</h3>
      <table><tbody>
        <tr><td><b>NVFP4</b></td><td>4-bit FP4 E2M1 weights (group size 16) with FP8 E4M3 group scales &amp; FP32 global scale (g<sub>e</sub>/2688)</td></tr>
        <tr><td><b>MXFP8</b></td><td>8-bit FP8 E4M3 weights (group size 32) with FP8 E8M0 power-of-two group scales</td></tr>
        <tr><td><b>SIMDgroup (SG)</b></td><td>32-thread lockstep execution wave on Apple GPU; two SGs share 8 output rows per tile</td></tr>
        <tr><td><b>VPT</b></td><td>Values Per Thread loaded per K-slice (<span class="n">BLOCK = VPT × 32</span> weights per step)</td></tr>
        <tr><td><b>L2 / SLC</b></td><td>GPU L2 cache &amp; System Level Cache; destination of the single-primitive shared scratch allocation (cache residency unmeasured)</td></tr>
        <tr><td><b>D-Cut τ</b></td><td>Cumulative path probability threshold pruning speculative draft branches (r ≤ 1 kept unconditionally)</td></tr>
        <tr><td><b>KL</b></td><td>Kullback–Leibler divergence measuring next-token probability shift vs BF16 baseline</td></tr>
        <tr><td><b>PPL</b></td><td>Perplexity delta on the PPL_TEXTS corpus; M = 1 quality gate rejects regressions &gt; +0.50%</td></tr>
        <tr><td><b>SDPA</b></td><td>Scaled Dot-Product Attention; baseline vector SDPA sweeps K/V up to 3R passes</td></tr>
        <tr><td><b>sconv</b></td><td>4-tap causal depthwise short convolution on K/V (<span class="n">fused_kv_sconv_head_prep</span>) and post-MoE hidden activations</td></tr>
        <tr><td><b>run_tile&lt;V&gt;</b></td><td>Templated Metal MoE kernel scoring V = 1..4 co-routed token rows per decoded weight load</td></tr>
      </tbody></table>
    `;
    back.appendChild(modal);
    back.addEventListener("click", (e) => {
      if (e.target === back || (e.target as HTMLElement).id === "help-close") this.toggleHelp(false);
    });
    back.addEventListener("keydown", (e) => {
      if (e.key !== "Tab") return;
      const focusables = [...modal.querySelectorAll<HTMLElement>("button, a, input, [tabindex]")].filter((el) => !el.hasAttribute("disabled"));
      if (!focusables.length) return;
      const first = focusables[0]!;
      const last = focusables[focusables.length - 1]!;
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    });
    return back;
  }

  isHelpOpen() {
    return !this.helpModal.classList.contains("hidden");
  }

  toggleHelp(open?: boolean) {
    const next = open ?? this.helpModal.classList.contains("hidden");
    const wasOpen = this.isHelpOpen();
    this.helpModal.classList.toggle("hidden", !next);
    if (next && !wasOpen) {
      this.helpReturnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      const closeBtn = this.helpModal.querySelector<HTMLElement>("#help-close");
      closeBtn?.focus();
    } else if (!next && wasOpen) {
      this.helpReturnFocus?.focus();
      this.helpReturnFocus = null;
    }
  }

  toggleChrome() {
    const hidden = this.appRoot.classList.toggle("hud-hidden");
    this.hideChromeBtn.textContent = hidden ? "Show HUD" : "Hide HUD";
    this.hideChromeBtn.classList.toggle("on", hidden);
    this.hideChromeBtn.setAttribute("aria-pressed", String(hidden));
    this.host.invalidateBlockers();
  }

  toggleDrawer(which: "cap" | "rail") {
    const target = which === "cap" ? this.cap : this.rail;
    const other = which === "cap" ? this.rail : this.cap;
    other.classList.remove("open");
    const open = target.classList.toggle("open");
    this.backdrop.classList.toggle("open", open);
    this.capDrawerBtn.setAttribute("aria-expanded", String(this.cap.classList.contains("open")));
    this.railDrawerBtn.setAttribute("aria-expanded", String(this.rail.classList.contains("open")));
    this.host.invalidateBlockers();
  }

  hasOpenDrawer(): boolean {
    return (
      this.cap.classList.contains("open") ||
      this.rail.classList.contains("open") ||
      !this.popoverEl.classList.contains("hidden")
    );
  }

  dismissTopOverlay(): boolean {
    if (this.isHelpOpen()) {
      this.toggleHelp(false);
      return true;
    }
    if (!this.popoverEl.classList.contains("hidden")) {
      this.closePopover(true);
      return true;
    }
    const capOpen = this.cap.classList.contains("open");
    const railOpen = this.rail.classList.contains("open");
    if (capOpen || railOpen) {
      const active = typeof document !== "undefined" ? (document.activeElement as HTMLElement | null) : null;
      const focusInCap = capOpen && Boolean(active && this.cap.contains(active));
      const focusInRail = railOpen && Boolean(active && this.rail.contains(active));
      this.cap.classList.remove("open");
      this.rail.classList.remove("open");
      this.backdrop.classList.remove("open");
      this.capDrawerBtn.setAttribute("aria-expanded", "false");
      this.railDrawerBtn.setAttribute("aria-expanded", "false");
      this.host.invalidateBlockers();
      if (focusInCap) this.capDrawerBtn.focus({ preventScroll: true });
      else if (focusInRail) this.railDrawerBtn.focus({ preventScroll: true });
      return true;
    }
    return false;
  }

  closeDrawers() {
    this.cap.classList.remove("open");
    this.rail.classList.remove("open");
    this.backdrop.classList.remove("open");
    this.capDrawerBtn.setAttribute("aria-expanded", "false");
    this.railDrawerBtn.setAttribute("aria-expanded", "false");
    this.closePopover(false);
    this.toggleHelp(false);
    this.host.invalidateBlockers();
  }

  stepScene(dir: number) {
    const idx = SCENE_ORDER.indexOf(this.store.s.scene);
    const next = SCENE_ORDER[(idx + dir + SCENE_ORDER.length) % SCENE_ORDER.length]!;
    this.store.set({ scene: next, viewIdx: undefined, pinKey: undefined });
  }

  storyIndex(): number {
    return this.storyIdx;
  }

  startStory(idx = 0) {
    const n = STORY_CHAPTERS.length;
    this.storyIdx = ((idx % n) + n) % n;
    const ch = STORY_CHAPTERS[this.storyIdx]!;
    if (this.cap.classList.contains("folded")) {
      this.cap.classList.remove("folded");
      this.capFoldBtn.textContent = "–";
      this.capFoldBtn.setAttribute("aria-expanded", "true");
      this.capFoldBtn.setAttribute("aria-label", "Collapse notes");
      this.capFoldBtn.title = "Collapse notes";
    }
    this.store.applyPreset(ch.preset);
    const patch: Partial<State> = {
      scene: ch.scene,
      after: ch.after,
      explode: ch.explode,
      viewIdx: ch.viewIdx ?? 0,
      opts: { ...(ch.opts ?? {}) },
    };
    if (ch.attn) patch.attn = ch.attn;
    if (ch.shortlist) patch.shortlist = ch.shortlist;
    if (ch.dcut) patch.dcut = ch.dcut;
    this.store.set(patch);
    this.storyBtn.classList.add("on");
    this.storyBtn.setAttribute("aria-pressed", "true");
    if (typeof window !== "undefined" && window.innerWidth <= 1140 && !this.cap.classList.contains("open")) {
      this.toggleDrawer("cap");
    }
    this.renderStoryBar(ch);
    this.liveAnnouncer.textContent = `Story chapter ${this.storyIdx + 1} of ${n}: ${ch.title}`;
    this.host.invalidateBlockers();
  }

  toggleStory() {
    if (this.storyIdx >= 0) this.stopStory();
    else this.startStory(0);
  }

  stepStory(delta: number) {
    if (this.storyIdx < 0) this.startStory(0);
    else this.startStory(this.storyIdx + delta);
  }

  stopStory() {
    this.storyIdx = -1;
    this.storyBar.classList.add("hidden");
    this.storyBtn.classList.remove("on");
    this.storyBtn.setAttribute("aria-pressed", "false");
    this.host.invalidateBlockers();
  }

  private renderStoryBar(ch: StoryChapter) {
    const n = STORY_CHAPTERS.length;
    this.storyBar.classList.remove("hidden");
    this.storyKEl.textContent = `Chapter ${this.storyIdx + 1} / ${n}`;
    this.storyTitleEl.textContent = ch.title;
    this.storyTakeawayEl.textContent = ch.takeaway;
  }

  resetCamera() {
    this.selectView(0);
  }

  selectView(index: number) {
    const v = this.host.active?.views[index];
    if (!v) return;
    // A repeated selection restores the preset after a manual orbit.
    if (this.store.s.viewIdx === index) this.engine?.flyTo(v.pos, v.target, 550, v.bounds);
    else this.store.set({ viewIdx: index });
  }

  announce(msg: string) {
    this.liveAnnouncer.textContent = msg;
  }

  async copyShareLink(button = this.shareBtn) {
    const pinKey = this.pinned?.field && this.pinned.index !== undefined ? `${this.pinned.field}:${this.pinned.index}` : undefined;
    const snapState: State = {
      ...this.store.s,
      tMs: this.host.t,
      pinKey,
    };
    const hash = toHashString(snapState);
    const url = `${location.origin}${location.pathname}${hash}`;
    try {
      await navigator.clipboard.writeText(url);
      button.textContent = "Copied!";
    } catch {
      location.hash = hash;
      button.textContent = "In URL";
    }
    this.announce(button.textContent);
    setTimeout(() => {
      button.textContent = "Share";
    }, 1500);
  }

  showFallback(reason: string) {
    this.fallbackEl.style.display = "flex";
    this.fallbackEl.classList.remove("hidden");
    this.fallbackEl.innerHTML = `<div class="gl-fallback-card">
      <h2>3D WebGL stage unavailable</h2>
      <p>${reason}</p>
      <p class="m">All benchmark milestones, telemetry provenance, live equations, and parameter controls remain interactive below.</p>
    </div>`;
  }

  hideFallback() {
    this.fallbackEl.style.display = "none";
    this.fallbackEl.classList.add("hidden");
  }

  private buildRail() {
    const r = this.rail;
    const s = this.store;

    const head = h("div", { class: "rail-head" });
    head.appendChild(h("h3", { style: "margin:0" }, "Milestone"));
    const ha = h("div", { class: "rail-head-actions" });
    this.resetBtn = h("button", { type: "button", class: "reset-btn hidden", title: "Revert parameters to selected milestone" }, "Reset");
    this.resetBtn.addEventListener("click", () => s.resetToPreset());
    const closeBtn = h("button", { type: "button", class: "rail-close", "aria-label": "Close controls" }, "×");
    closeBtn.addEventListener("click", () => this.closeDrawers());
    ha.append(this.resetBtn, closeBtn);
    head.appendChild(ha);

    const ms = h("section");
    ms.appendChild(head);
    const list = h("div", { class: "presets", role: "radiogroup", "aria-label": "Experiment milestone" });
    PRESET_ORDER.forEach((id, idx) => {
      const p = PRESETS[id];
      const b = h(
        "button",
        { type: "button", role: "radio", class: p.rejected ? "rej" : "", title: `${p.session} · ${p.notes.join(" ")}` },
        `<span>${p.label}${p.rejected ? " <i>rejected</i>" : ""}</span><span class="num">${p.anchor.tps.v.toFixed(2)}</span>`,
      );
      b.addEventListener("click", () => s.applyPreset(id));
      b.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
        e.preventDefault();
        e.stopPropagation();
        const dir = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : -1;
        const nextIdx =
          e.key === "Home" ? 0 : e.key === "End" ? PRESET_ORDER.length - 1 : (idx + dir + PRESET_ORDER.length) % PRESET_ORDER.length;
        const nextId = PRESET_ORDER[nextIdx]!;
        s.applyPreset(nextId);
        this.presetRows.get(nextId)?.focus();
      });
      list.appendChild(b);
      this.presetRows.set(id, b);
    });
    this.presetSessionEl = h("div", { class: "preset-session" });
    this.presetKernelsEl = h("div", { class: "preset-kernels" });
    ms.append(list, this.presetSessionEl, this.presetKernelsEl);
    r.appendChild(ms);

    const sec = (title: string) => {
      const d = h("section");
      d.appendChild(h("h3", {}, title));
      r.appendChild(d);
      return d;
    };
    const row = (
      parent: HTMLElement,
      labelHtml: string,
      ctl: HTMLElement,
      title = "",
      relKey?: RelevantControl,
      diffKey?: keyof typeof CONTROL_SCHEMAS,
      forId?: string,
    ) => {
      const d = h("div", { class: "row", title });
      const lb = h("label", forId ? { for: forId } : {}, labelHtml);
      if (diffKey) {
        const dot = h("span", { class: "diff-dot", title: "Modified from preset", style: "display:none" });
        lb.appendChild(dot);
        this.railDiffDots.set(diffKey, dot);
      }
      d.appendChild(lb);
      if (relKey === "dcut" || relKey === "attn" || relKey === "l2023") {
        const wrap = h("div", { class: "ctl-stack" });
        const noteEl = h("div", { class: "ctl-note hidden" });
        wrap.append(ctl, noteEl);
        d.appendChild(wrap);
        this.railNotes.set(relKey, noteEl);
      } else {
        d.appendChild(ctl);
      }
      parent.appendChild(d);
      if (relKey) this.railRows.set(relKey, d);
    };

    const view = sec("View");
    const exId = nextId("ctl-explode");
    this.explode = h("input", { id: exId, type: "range", min: "0", max: "1", step: "0.01", "aria-label": "Explode" });
    this.explode.addEventListener("input", () => s.set({ explode: Number(this.explode.value) }));
    this.explodeVal = h("span", { class: "num" });
    const ex = h("div", { class: "slider" });
    ex.append(this.explode, this.explodeVal);
    row(view, "Explode <kbd>E</kbd>", ex, "Separate the 3D matrix along Z, Y, and X", undefined, undefined, exId);

    this.segs.after = seg(
      "Kernels comparison",
      [
        { v: "before", label: "Before", hint: "Stock or baseline implementation" },
        { v: "after", label: "After", hint: "Optimized kernel stack" },
      ],
      (v) => s.set({ after: v === "after" }),
    ) as Seg<string>;
    row(view, "Kernels <kbd>B</kbd>", this.segs.after.el, "Naive/stock baseline vs optimized kernels", "after");

    this.segs.proj = seg(
      "Camera projection",
      [
        { v: "persp", label: "Persp" },
        { v: "ortho", label: "Iso" },
      ],
      (v) => s.set({ proj: v as State["proj"] }),
    ) as Seg<string>;
    row(view, "Camera <kbd>O</kbd>", this.segs.proj.el, "Perspective vs architectural isometric projection");

    this.segs.theme = seg(
      "Color theme",
      [
        { v: "light", label: "Light" },
        { v: "dark", label: "Dark" },
      ],
      (v) => s.set({ theme: v as State["theme"] }),
    ) as Seg<string>;
    row(view, "Theme <kbd>T</kbd>", this.segs.theme.el);

    const par = sec("Parameters");
    const rId = nextId("ctl-rows");
    this.rInput = h("input", {
      id: rId,
      type: "range",
      min: String(CONTROL_SCHEMAS.R.min),
      max: String(CONTROL_SCHEMAS.R.max),
      step: "1",
      "aria-label": CONTROL_SCHEMAS.R.label,
    });
    this.rInput.addEventListener("input", () => s.set({ R: Number(this.rInput.value) }));
    this.rVal = h("span", { class: "num" });
    const rr = h("div", { class: "slider" });
    rr.append(this.rInput, this.rVal);
    row(par, "Rows R", rr, CONTROL_SCHEMAS.R.hint, "R", "R", rId);

    this.segs.workload = seg("Routing mix", CONTROL_SCHEMAS.workload.options, (v) => s.set({ workload: v as State["workload"] })) as Seg<string>;
    row(par, "Routing mix", this.segs.workload.el, CONTROL_SCHEMAS.workload.hint, "workload", "workload");

    this.segs.dcut = seg("D-Cut threshold", CONTROL_SCHEMAS.dcut.options, (v) => s.set({ dcut: v as State["dcut"] })) as Seg<string>;
    row(par, "D-Cut τ", this.segs.dcut.el, CONTROL_SCHEMAS.dcut.hint, "dcut", "dcut");

    this.segs.attn = seg("Attention precision", CONTROL_SCHEMAS.attn.options, (v) => {
      const nextAttn = v as State["attn"];
      const rmNow = this.host.round;
      const forcedBf16 =
        rmNow.effectiveTier === "stock" ||
        (PRESETS[s.s.preset].tier === "turbo" && !s.s.after && !(s.s.preset === "exp12" && !s.s.after));
      if (forcedBf16 && nextAttn !== "bf16") {
        s.set({ attn: nextAttn, after: true });
      } else {
        s.set({ attn: nextAttn });
      }
    }) as Seg<string>;
    row(par, "Attention", this.segs.attn.el, CONTROL_SCHEMAS.attn.hint, "attn", "attn");

    this.segs.shortlist = seg("Drafter shortlist", CONTROL_SCHEMAS.shortlist.options, (v) => s.set({ shortlist: v as State["shortlist"] })) as Seg<string>;
    row(par, "Shortlist", this.segs.shortlist.el, CONTROL_SCHEMAS.shortlist.hint, "shortlist", "shortlist");

    this.segs.l2023 = seg("Layers 20-23 format", CONTROL_SCHEMAS.l2023.options, (v) => {
      const nextL2023 = v as State["l2023"];
      if (s.s.preset === "exp12" && !s.s.after && nextL2023 === "nvfp4") {
        s.set({ l2023: nextL2023, after: true });
      } else {
        s.set({ l2023: nextL2023 });
      }
    }) as Seg<string>;
    row(par, "Layers 20–23", this.segs.l2023.el, CONTROL_SCHEMAS.l2023.hint, "l2023", "l2023");

    this.perf = h("div", { class: "perf m" });
    r.appendChild(this.perf);
    r.appendChild(h("div", { class: "keys m" }, "<kbd>0</kbd>–<kbd>6</kbd> views · <kbd>Space</kbd> play · <kbd>?</kbd> all keys"));
  }

  private buildPlayback() {
    const bar = h("div", { class: "play" });
    this.playBtn = h("button", { type: "button", class: "pb", title: "Play or pause (Space)", "aria-label": "Play or pause" });
    this.playBtn.addEventListener("click", () => {
      const nextPlay = !this.store.s.playing;
      this.store.set({ playing: nextPlay, tMs: nextPlay ? undefined : this.host.t });
    });

    const speed = seg(
      "Playback speed",
      [
        { v: "0.25", label: "¼×" },
        { v: "1", label: "1×" },
        { v: "2", label: "2×" },
      ],
      (v) => this.store.set({ speed: Number(v) }),
    );
    this.segs.speed = speed as Seg<string>;

    const prev = h("button", { type: "button", class: "pb", title: "Previous step (←)", "aria-label": "Previous step" }, "‹");
    const next = h("button", { type: "button", class: "pb", title: "Next step (→)", "aria-label": "Next step" }, "›");
    prev.addEventListener("click", () => this.step(-1));
    next.addEventListener("click", () => this.step(1));
    this.stepRead = h("span", { class: "stepname" });

    const sc = h("div", { class: "scrubwrap" });
    this.overview = h("div", { class: "overview", title: "Schematic round sequence (click to seek; per-stage ms unmeasured)" });
    this.overview.addEventListener("click", (e) => {
      const rect = this.overview.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const [w0, w1] = this.host.window;
      const targetT = frac * this.host.plan.total;
      this.host.t = Math.min(w1, Math.max(w0, targetT));
      this.store.set({ playing: false, tMs: this.host.t });
      this.engine?.markDirty();
      this.frame();
    });
    this.ovWin = h("div", { class: "ovwin" });
    this.ovHead = h("div", { class: "ovhead" });
    this.overview.append(this.ovWin, this.ovHead);

    this.scrub = h("input", { type: "range", min: "0", max: "1", step: "0.0005", "aria-label": "Round time" });
    this.scrub.addEventListener("pointerdown", (e) => {
      this.scrubbing = true;
      try {
        this.scrub.setPointerCapture(e.pointerId);
      } catch {
        // ignore if unsupported
      }
      if (this.store.s.playing) this.store.set({ playing: false });
    });
    this.scrub.addEventListener("input", () => {
      const [a, b] = this.host.window;
      this.host.t = a + (b - a) * Number(this.scrub.value);
      this.engine?.markDirty();
      this.frame();
    });
    this.scrub.addEventListener("change", () => {
      this.store.set({ playing: false, tMs: this.host.t });
    });
    sc.append(this.overview, this.scrub);
    this.tRead = h("span", { class: "num tread" });
    bar.append(this.playBtn, speed.el, prev, this.stepRead, next, sc, this.tRead);
    return bar;
  }

  /** Step cleanly across ALL discrete events of the active scene window (100% forward/reverse reachable). */
  step(dir: number) {
    const events = this.host.events(this.store.s);
    if (!events.length) return;
    const t = this.host.t;
    let idx = -1;
    for (let i = 0; i < events.length; i++) {
      if ((events[i]!.start ?? events[i]!.t) <= t + 1e-6) idx = i;
    }
    const nextIdx =
      idx < 0
        ? dir > 0
          ? 0
          : events.length - 1
        : (idx + dir + events.length) % events.length;
    this.host.t = events[nextIdx]!.t;
    this.store.set({ playing: false, tMs: this.host.t });
    this.engine?.markDirty();
    this.frame();
  }

  renderOverview() {
    const plan = this.host.plan;
    this.overview.querySelectorAll(".ovseg").forEach((e) => e.remove());
    const total = Math.max(1e-6, plan.total);
    for (const st of plan.stages) {
      const d = h("div", { class: `ovseg ov-${st.id}` });
      d.style.left = `${(st.t0 / total) * 100}%`;
      d.style.width = `${((st.t1 - st.t0) / total) * 100}%`;
      this.overview.insertBefore(d, this.ovWin);
    }
    const [a, b] = this.host.window;
    this.ovWin.style.left = `${(a / total) * 100}%`;
    this.ovWin.style.width = `${Math.max(0.6, ((b - a) / total) * 100)}%`;
  }

  setScene(mod: SceneModule) {
    const s = this.store.s;
    this.pinned = null;
    this.hovered = null;
    this.lastPinClockKey = "";
    this.lastHoverClockKey = "";
    this.lastInspMarkup = "";
    this.inspect(null);

    if (this.lastSceneId !== mod.id) {
      this.cap.scrollTop = 0;
      this.lastSceneId = mod.id;
    }

    // Scene options (retain handles so onState updates them!)
    this.capOpts.innerHTML = "";
    this.capOptSegs = [];
    for (const o of mod.options ?? []) {
      const sg = seg(o.label, o.values, (v) => {
        const spec = o.values.find((x) => x.v === v);
        const nextOpts: Record<string, string> = {
          ...this.store.s.opts,
          [`${mod.id}.${o.key}`]: v,
        };
        if (spec?.also) {
          for (const [ak, av] of Object.entries(spec.also)) nextOpts[`${mod.id}.${ak}`] = av;
        }
        const patch: Partial<State> = { opts: nextOpts };
        if (o.key === "layer" || o.key === "pass") {
          if (this.store.s.playing) {
            patch.tMs = undefined;
          } else {
            const previewState = { ...this.store.s, opts: nextOpts };
            const nextWin = mod.window?.(this.host.plan, previewState) ?? [0, this.host.plan.total];
            patch.tMs = nextWin[0];
          }
        }
        this.store.set(patch);
      });
      const d = h("div", { class: "row" });
      d.appendChild(h("label", {}, o.label));
      const wrap = h("div", { class: "opt-ctrl" });
      const noteEl = o.activeNote ? h("div", { class: "opt-active-note hidden" }) : null;
      wrap.appendChild(sg.el);
      if (noteEl) wrap.appendChild(noteEl);
      d.appendChild(wrap);
      this.capOpts.appendChild(d);
      this.capOptSegs.push({ key: o.key, def: o.def, opt: o, seg: sg, noteEl });
    }
    this.syncSceneOptions(s);

    // Camera presets + reset cue
    this.capViews.innerHTML = "";
    this.capViewBtns = [];
    const rawIdx = s.viewIdx ?? 0;
    const activeViewIdx = rawIdx >= 0 && rawIdx < mod.views.length ? rawIdx : 0;
    mod.views.forEach((v, idx) => {
      const b = h("button", { type: "button", class: `view${idx === activeViewIdx ? " on" : ""}` }, v.name);
      b.addEventListener("click", () => this.selectView(idx));
      this.capViews.appendChild(b);
      this.capViewBtns.push(b);
    });

    this.renderObjects(mod, s);
    this.updateControlGuidance(s);

    this.liveAnnouncer.textContent = `Scene ${SCENE_META[mod.id].index}: ${mod.title}`;
    this.capBody.innerHTML = mod.caption(s, this.host.metaCtx());
    this.renderOverview();
  }

  private syncSceneOptions(s: State) {
    const active = this.host.active;
    if (!active) return;
    const meta = this.host.metaCtx();
    for (const item of this.capOptSegs) {
      const matched = item.opt.match ? item.opt.match(s) : this.store.opt(active.id, item.key, item.def);
      item.seg.set(matched);
      if (item.noteEl) {
        const note = item.opt.activeNote?.(s, meta) ?? null;
        item.noteEl.textContent = note ?? "";
        item.noteEl.classList.toggle("hidden", !note);
      }
    }
  }

  private updateControlGuidance(s: State) {
    const activeId = this.host.active?.id ?? s.scene;
    const rel = new Set(SCENE_META[activeId].relevantControls);
    const rm = this.host.round;
    for (const [k, rowEl] of this.railRows) {
      const relevant = rel.has(k);
      rowEl.classList.toggle("dim", !relevant);
      rowEl.title = relevant ? REL_NOTE[k] : `Does not alter ${SCENE_META[activeId].tab} geometry`;
    }
    const setNote = (key: RelevantControl, text: string | null) => {
      const el = this.railNotes.get(key);
      if (!el) return;
      el.textContent = text ?? "";
      el.classList.toggle("hidden", !text);
    };

    if (rm.l2023Effective !== s.l2023) {
      const reqLbl = CONTROL_SCHEMAS.l2023.options.find((o) => o.v === s.l2023)?.label ?? s.l2023.toUpperCase();
      const effLbl = CONTROL_SCHEMAS.l2023.options.find((o) => o.v === rm.l2023Effective)?.label ?? rm.l2023Effective.toUpperCase();
      const note = `Before forces ${effLbl} control (requested: ${reqLbl})`;
      setNote("l2023", note);
      const l20Row = this.railRows.get("l2023");
      if (l20Row && rel.has("l2023")) l20Row.title = note;
    } else {
      setNote("l2023", null);
    }

    if (rm.attnPrecEffective !== s.attn) {
      const reqLbl = CONTROL_SCHEMAS.attn.options.find((o) => o.v === s.attn)?.label ?? s.attn;
      const reason = rm.effectiveTier === "stock" ? "Stock forces BF16" : "Before forces BF16 baseline";
      const note = `${reason} (requested: ${reqLbl})`;
      setNote("attn", note);
      const attnRow = this.railRows.get("attn");
      if (attnRow && rel.has("attn")) attnRow.title = note;
    } else {
      setNote("attn", null);
    }

    const dcutRow = this.railRows.get("dcut");
    if (rel.has("dcut")) {
      if (rm.gpuRowSkip) {
        const msg = `GPU row_mask active (Turbo): executes ${rm.execRows}/${rm.activeWidth} rows (${rm.execRoutes} routes, ${rm.routing.sample.unique} distinct experts, ${rm.routing.totalPasses} passes)`;
        if (dcutRow) dcutRow.title = msg;
        setNote("dcut", `GPU row_mask: ${rm.execRows}/${rm.activeWidth} rows (${rm.execRoutes} routes, ${rm.routing.sample.unique} experts)`);
      } else if (s.dcut !== "off" && !rm.draft.drafterInvoked) {
        const msg = "R = 1: no draft tree to prune (GPU row_mask requires Turbo + R > 1)";
        if (dcutRow) dcutRow.title = msg;
        setNote("dcut", "R = 1: no draft tree (GPU row_mask requires Turbo + R > 1)");
      } else if (s.dcut !== "off") {
        const tierName = rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal";
        const msg = `${tierName} executes all ${rm.activeWidth} rows (only Turbo consumes GPU row_mask; tree keeps ${rm.activeTreeRows}/${rm.activeWidth})`;
        if (dcutRow) dcutRow.title = msg;
        setNote("dcut", `${tierName} runs all ${rm.activeWidth} rows (no GPU row_mask)`);
      } else {
        if (dcutRow) dcutRow.title = `D-Cut off: all ${rm.activeWidth} rows executed (Turbo consumes GPU row_mask when τ > 0 and R > 1)`;
        setNote("dcut", null);
      }
    } else {
      setNote("dcut", null);
    }
  }

  private moeTokenRange() {
    const isDown = moeProjectionAt(this.host.plan, this.host.t) === "down";
    const len = isDown ? this.host.round.routing.sample.routes.length : this.host.round.activeWidth;
    const maxIdx = Math.max(0, len - 1);
    return {
      isDown,
      maxIdx,
      rangeText: isDown ? `HID 0–${maxIdx}` : `x 0–${maxIdx}`,
      ariaLabel: isDown ? `SwiGLU intermediate row index (0–${maxIdx})` : `Activation row index (0–${maxIdx})`,
    };
  }

  pinObject(field: string, index: number, announcement?: string): InspectInfo | null {
    const hit = this.engine?.pinByName(field, index);
    const info = hit?.info ?? this.host.describeField(field, index);
    if (!info) return null;
    this.inspect({ ...info, field, index }, true);
    const plainTitle = info.title.replace(/<[^>]*>/g, "");
    this.liveAnnouncer.textContent = announcement ?? `Selected ${plainTitle}`;
    if (this.cap.classList.contains("open")) {
      this.closeDrawers();
      this.inspEl.querySelector<HTMLElement>(".insp-close")?.focus({ preventScroll: true });
    }
    return info;
  }

  private renderObjects(mod: SceneModule, s: State) {
    const objs = mod.objects?.(s, this.host.metaCtx()) ?? [];
    this.capObjs.innerHTML = "";
    this.lastObjStepKey = "";
    if (objs.length) {
      this.capObjs.style.display = "block";
      const sum = h("summary", {}, `Inspectable objects (${objs.length})`);
      const list = h("div", { class: "obj-list" });
      for (const obj of objs) {
        const b = h("button", { type: "button", class: "obj-btn" }, obj.label);
        b.addEventListener("click", () => {
          this.pinObject(obj.field, obj.index);
        });
        list.appendChild(b);
      }
      this.capObjs.append(sum, list);
      if (mod.id === "pipeline") {
        const firstRouted = this.host.round.routing.sample.runs[0]?.expert ?? 0;
        const prec = this.host.round.attnPrecEffective;
        const detailRow = h("div", { class: "obj-detail-row" });
        const projSel = h("select", { class: "obj-sel", "aria-label": "Active layer projection" }) as HTMLSelectElement;
        const projMeta: [string, "q" | "gate" | "v" | "k" | "r" | "sink" | "o"][] = [
          ["Q", "q"],
          ["Gate", "gate"],
          ["V", "v"],
          ["K", "k"],
          ["R", "r"],
          ["Sink", "sink"],
          ["O", "o"],
        ];
        projMeta.forEach(([name, id], idx) => {
          projSel.appendChild(h("option", { value: String(idx) }, `${idx}: ${name} (${projPrecTag(prec, id)})`));
        });
        const inspectDetail = (idx: number) => {
          this.pinObject("detail", idx);
        };
        const projBtn = h("button", { type: "button", class: "obj-btn obj-proj-go" }, "Proj");
        projSel.addEventListener("change", () => inspectDetail(Number(projSel.value)));
        projBtn.addEventListener("click", () => inspectDetail(Number(projSel.value)));

        const expIn = h("input", {
          type: "number",
          class: "obj-num",
          min: "0",
          max: "127",
          value: String(firstRouted),
          "aria-label": "Active layer expert index (0–127)",
        }) as HTMLInputElement;
        const expBtn = h("button", { type: "button", class: "obj-btn obj-exp-go" }, "Expert");
        const openExpert = () => {
          const parsed = Math.max(0, Math.min(127, Math.round(Number(expIn.value) || 0)));
          expIn.value = String(parsed);
          inspectDetail(7 + parsed);
        };
        expBtn.addEventListener("click", openExpert);
        expIn.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            openExpert();
          }
        });
        detailRow.append(projSel, projBtn, expIn, expBtn);
        this.capObjs.appendChild(detailRow);
      } else if (mod.id === "moe-cube" && (s.opts["moe-cube.scale"] ?? "full") !== "toy") {
        const tokRange = this.moeTokenRange();
        const detailRow = h("div", { class: "obj-detail-row moe-row-picker" });
        const rangeEl = h("span", { class: "obj-tok-range" }, tokRange.rangeText);
        const initVal =
          this.pinned?.field === "tokens" && this.pinned.index !== undefined && this.pinned.index <= tokRange.maxIdx
            ? String(this.pinned.index)
            : "0";
        const tokIn = h("input", {
          type: "number",
          class: "obj-num obj-tok-num",
          min: "0",
          max: String(tokRange.maxIdx),
          value: initVal,
          "aria-label": tokRange.ariaLabel,
        }) as HTMLInputElement;
        const tokBtn = h("button", { type: "button", class: "obj-btn obj-tok-go" }, "Row");
        const openRow = () => {
          const live = this.moeTokenRange();
          const raw = tokIn.value.trim();
          const parsed = Number(raw);
          if (raw === "" || !Number.isInteger(parsed) || parsed < 0 || parsed > live.maxIdx) {
            tokIn.setAttribute("aria-invalid", "true");
            this.liveAnnouncer.textContent = `Invalid ${live.isDown ? "intermediate" : "activation"} row index ${raw || "(empty)"} (valid range 0–${live.maxIdx})`;
            return;
          }
          tokIn.removeAttribute("aria-invalid");
          tokIn.value = String(parsed);
          const projTag = live.isDown ? "down_proj" : "up_proj";
          const hit = this.engine?.pinByName("tokens", parsed);
          const info = hit?.info ?? this.host.describeField("tokens", parsed);
          if (info) {
            const plainTitle = info.title.replace(/<[^>]*>/g, "");
            const routeDetail =
              info.rows.find(([k]) => k === "Route" || k === "Routes")?.[1]?.replace(/<[^>]*>/g, "") ?? "";
            const msg = `Selected ${projTag} ${plainTitle}${routeDetail ? ` — ${routeDetail}` : ""}`;
            this.inspect({ ...info, field: "tokens", index: parsed }, true);
            this.liveAnnouncer.textContent = msg;
            if (this.cap.classList.contains("open")) {
              this.closeDrawers();
              this.inspEl.querySelector<HTMLElement>(".insp-close")?.focus({ preventScroll: true });
            }
          }
        };
        tokIn.addEventListener("input", () => {
          const live = this.moeTokenRange();
          const raw = tokIn.value.trim();
          const parsed = Number(raw);
          if (raw !== "" && Number.isInteger(parsed) && parsed >= 0 && parsed <= live.maxIdx) {
            tokIn.removeAttribute("aria-invalid");
          }
        });
        tokBtn.addEventListener("click", openRow);
        tokIn.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            openRow();
          }
        });
        detailRow.append(rangeEl, tokIn, tokBtn);
        this.capObjs.appendChild(detailRow);
      }
    } else {
      this.capObjs.style.display = "none";
    }
  }

  private highlightViewBtn(activeIdx: number) {
    const clamped = activeIdx >= 0 && activeIdx < this.capViewBtns.length ? activeIdx : 0;
    this.capViewBtns.forEach((b, i) => b.classList.toggle("on", i === clamped));
  }

  refreshCaption() {
    if (this.host.active) this.capBody.innerHTML = this.host.active.caption(this.store.s, this.host.metaCtx());
  }

  onState(s: State, ch: Set<Key> | null) {
    if (s.mode === "phase") {
      if (ch?.has("mode")) {
        if (this.storyIdx >= 0) this.stopStory();
        this.closeDrawers();
      }
      if (!ch?.has("scene") && !ch?.has("pinKey") && (this.pinned || this.hovered)) {
        this.lastPinClockKey = this.lastHoverClockKey = "";
        this.refreshInspector();
      }
      return;
    }
    const all = ch === null || ch.has("mode");
    const has = (k: Key) => all || ch!.has(k);

    if (has("scene")) {
      if (this.storyIdx >= 0 && STORY_CHAPTERS[this.storyIdx]!.scene !== s.scene) this.stopStory();
      this.tabs.forEach((b) => {
        const on = b.dataset.scene === s.scene;
        b.classList.toggle("on", on);
        if (on) b.setAttribute("aria-current", "page");
        else b.removeAttribute("aria-current");
      });
    }

    if (has("preset") || has("R") || has("workload") || has("dcut") || has("attn") || has("shortlist") || has("l2023") || has("after") || has("opts")) {
      this.lastPinClockKey = "";
      this.lastHoverClockKey = "";
      const effId = this.host.round.effectivePresetId;
      const rm = this.host.round;
      const p = PRESETS[effId];
      const bm = effectiveBenchmarkMeta(rm);
      for (const [id, b] of this.presetRows) {
        const on = id === effId;
        b.classList.toggle("on", on);
        b.setAttribute("aria-checked", String(on));
        b.tabIndex = on ? 0 : -1;
      }
      this.presetSessionEl.textContent = `${bm.session} · ${bm.promptScope}`;
      const attKeys = Number(this.store.opt("packed-attn", "keys", "512")) || 512;
      const attLayer = Number(this.store.opt("packed-attn", "layer", "3")) || 3;
      const attSliding = !(MODEL.globalLayers as readonly number[]).includes(attLayer);
      const kernList = formatActiveKernels(rm, attKeys, attSliding);
      this.presetKernelsEl.textContent = `Active kernels: ${kernList.join(" · ")}`;
      const diffs = new Set(diffConfigKeys(this.host.round.cfg, p.config));
      for (const [k, dot] of this.railDiffDots) dot.style.display = diffs.has(k) ? "inline-block" : "none";
      this.resetBtn.classList.toggle("hidden", diffs.size === 0 && this.host.tele.regime === "recorded");
    }
    if (has("viewIdx")) this.highlightViewBtn(s.viewIdx ?? 0);

    if (has("explode")) {
      this.explode.value = String(s.explode);
      this.explodeVal.textContent = `${Math.round(s.explode * 100)}%`;
    }
    if (all || has("R") || has("preset")) {
      const actR = this.host.round.activeWidth;
      this.rInput.value = String(actR);
      this.rVal.textContent = String(actR);
      this.rInput.disabled = !PRESETS[s.preset].drafter;
      this.rInput.title = this.rInput.disabled
        ? `No drafter in this milestone: fixed at 1 row${s.R !== actR ? ` (requested: ${s.R})` : ""}`
        : CONTROL_SCHEMAS.R.hint;
    }

    if (all || has("after")) this.segs.after.set(s.after ? "after" : "before");
    if (all || has("proj")) this.segs.proj.set(s.proj);
    if (all || has("theme")) this.segs.theme.set(s.theme);
    if (all || has("workload")) this.segs.workload.set(s.workload);
    if (all || has("dcut")) this.segs.dcut.set(s.dcut);
    if (all || has("preset") || has("after") || has("attn")) this.segs.attn.set(this.host.round.attnPrecEffective);
    if (all || has("shortlist")) this.segs.shortlist.set(s.shortlist);
    if (all || has("preset") || has("after") || has("l2023")) this.segs.l2023.set(this.host.round.l2023Effective);
    if (all || has("speed")) this.segs.speed.set(String(s.speed));
    if (all || has("playing")) {
      this.playBtn.textContent = s.playing ? "❚❚" : "▶";
      this.playBtn.setAttribute("aria-pressed", String(s.playing));
      this.playBtn.setAttribute("aria-label", s.playing ? "Pause timeline" : "Play timeline");
      this.playBtn.title = s.playing ? "Pause (Space)" : "Play (Space)";
    }

    const teleDirty =
      all || has("preset") || has("R") || has("workload") || has("dcut") || has("attn") || has("shortlist") || has("l2023") || has("after");
    const capDirty = teleDirty || has("opts") || has("scene");

    if (teleDirty) this.renderTelemetry();
    if (capDirty) {
      if (this.host.active) this.syncSceneOptions(s);
      this.updateControlGuidance(s);
      this.refreshCaption();
      if (this.host.active) this.renderObjects(this.host.active, s);
      this.renderOverview();
      this.lastPinClockKey = "";
      this.lastHoverClockKey = "";
      // Live-update pinned & hovered inspectors across arbitrary consecutive state changes; clear when removed/invalid!
      const pinChanged = this.refreshTrackedSlot("pinned");
      const hovChanged = this.refreshTrackedSlot("hovered");
      if (pinChanged || hovChanged) this.renderInspector();
      this.host.invalidateBlockers();
    }
    void WORKLOADS;
  }

  renderTelemetry() {
    const t = this.host.tele;
    const bm = effectiveBenchmarkMeta(this.host.round);
    const p = PRESETS[this.host.round.effectivePresetId];
    const regCls = t.regime === "what-if" ? "regime-whatif" : t.regime === "visual-diff" ? "regime-diff" : "regime-rec";
    const regTitle = t.regime === "recorded" ? "Recorded run" : t.regime === "visual-diff" ? "Visual diff" : "What-if roofline";
    const regSub =
      t.regime === "recorded"
        ? bm.session.split(" · ")[0]
        : t.regime === "visual-diff"
          ? `${this.store.s.after ? "After" : "Before"} comparison`
          : `ref ${p.anchor.tps.v.toFixed(1)} tok/s`;

    const items: { cls: string; dataIdx: number; top: string; val: string; bot: string; botCls: string }[] = [
      {
        cls: `tcell tsrc ${regCls}`,
        dataIdx: -1,
        top: regTitle,
        val: bm.short,
        bot: regSub ?? "",
        botCls: "m",
      },
      ...t.cells.map((c, i) => ({
        cls: `tcell${c.status ? ` ${c.status}` : ""}`,
        dataIdx: i,
        top: c.label,
        val: c.value,
        bot: TAG[c.kind]!,
        botCls: `m tag tag-${c.kind}`,
      })),
    ];

    if (this.teleSlots.length !== items.length) {
      this.teleEl.innerHTML = "";
      this.teleSlots = items.map((item) => {
        const btn = h("button", { type: "button", class: item.cls, "data-tcell": String(item.dataIdx) });
        const topEl = h("span", { class: "m" }, item.top);
        const valEl = h("span", { class: "v" }, item.val);
        const botEl = h("span", { class: item.botCls }, item.bot);
        btn.append(topEl, valEl, botEl);
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-tcell"));
          this.renderPopoverForIndex(idx, true);
        });
        this.teleEl.appendChild(btn);
        return { btn, topEl, valEl, botEl };
      });
    } else {
      items.forEach((item, i) => {
        const slot = this.teleSlots[i]!;
        slot.btn.className = item.cls;
        slot.btn.setAttribute("data-tcell", String(item.dataIdx));
        slot.topEl.textContent = item.top;
        slot.valEl.textContent = item.val;
        slot.botEl.className = item.botCls;
        slot.botEl.textContent = item.bot;
      });
    }

    if (this.openPopoverIdx !== null && !this.popoverEl.classList.contains("hidden")) {
      this.renderPopoverForIndex(this.openPopoverIdx, false, true);
    } else if (typeof document !== "undefined" && document.activeElement) {
      const focusedSlot = this.teleSlots.findIndex((s) => s.btn === document.activeElement);
      if (focusedSlot >= 0) {
        const cur = items[focusedSlot]!;
        this.liveAnnouncer.textContent = `Updated ${cur.top}: ${cur.val} (${cur.bot})`;
      }
    }
  }

  private closePopover(restoreFocus = false) {
    const active = typeof document !== "undefined" ? (document.activeElement as HTMLElement | null) : null;
    const focusInsidePopover = Boolean(active && this.popoverEl.contains(active));
    this.openPopoverIdx = null;
    this.popoverEl.classList.add("hidden");
    const ret = this.popoverReturnFocus;
    this.popoverReturnFocus = null;
    if (restoreFocus && ret && this.appRoot.contains(ret) && (focusInsidePopover || active === this.appRoot || active?.tagName === "BODY")) {
      ret.focus({ preventScroll: true });
    }
  }

  private renderPopoverForIndex(idx: number, userTriggered = false, announceUpdate = false) {
    const t = this.host.tele;
    const bm = effectiveBenchmarkMeta(this.host.round);
    const regTitle = t.regime === "recorded" ? "Recorded run" : t.regime === "visual-diff" ? "Visual diff" : "What-if roofline";
    if (userTriggered && typeof document !== "undefined" && document.activeElement instanceof HTMLElement) {
      if (!this.popoverEl.contains(document.activeElement)) {
        this.popoverReturnFocus = document.activeElement;
      }
    }
    if (idx < 0) {
      this.openPopover(
        idx,
        `${bm.label} (${regTitle})`,
        `Session: ${bm.session}. Scope: ${bm.promptScope}. ${bm.notes.join(" ")}`,
        announceUpdate,
      );
      return;
    }
    const cell = t.cells[idx];
    if (cell) this.openPopover(idx, `${cell.label}: ${cell.value} [${TAG[cell.kind]}]`, cell.note, announceUpdate);
    else this.closePopover(false);
  }

  private openPopover(idx: number, title: string, body: string, announceUpdate = false) {
    this.openPopoverIdx = idx;
    this.popoverEl.classList.remove("hidden");
    this.popTitleEl.textContent = title;
    this.popBodyEl.innerHTML = body;
    if (announceUpdate) {
      const plain = this.popBodyEl.textContent?.trim() || "";
      this.liveAnnouncer.textContent = `Updated ${title}${plain ? ` — ${plain}` : ""}`;
    }
  }

  frame() {
    if (this.store.s.mode === "phase") return this.refreshInspector();
    const plan = this.host.plan;
    const [a, b] = this.host.window;
    if (!this.scrubbing) {
      const sv = String((this.host.t - a) / Math.max(1e-6, b - a));
      if (sv !== this.lastScrub) {
        this.lastScrub = sv;
        this.scrub.value = sv;
      }
    }
    const meta = this.host.metaCtx();
    const customPhase = this.host.active?.phaseLabel?.(this.host.t, this.store.s, meta) ?? null;
    const customTime = this.host.active?.timeDisplay?.(this.host.t, this.store.s, meta) ?? null;
    const st = stepAt(plan, this.host.t);
    const hasDraft = plan.stages[0]?.id === "draft";
    const stepTxt = customPhase ?? STEP_NAMES[st.step]!;
    if (stepTxt !== this.lastStepTxt) {
      this.lastStepTxt = stepTxt;
      this.stepRead.textContent = stepTxt;
    }
    const seqPos = st.visit
      ? `Visit ${st.visit.visit + 1}/48 · L${st.visit.layer}`
      : st.step === 0
        ? "Stage 1/3"
        : `Stage ${hasDraft ? "3/3" : "2/2"}`;
    const tTxt = customTime ?? `${seqPos} · ${plan.total.toFixed(2)} ms round`;
    if (tTxt !== this.lastTReadTxt) {
      this.lastTReadTxt = tTxt;
      this.tRead.textContent = tTxt;
    }
    const pct = `${((this.host.t / Math.max(1e-6, plan.total)) * 100).toFixed(2)}%`;
    if (pct !== this.lastOvPct) {
      this.lastOvPct = pct;
      this.ovHead.style.left = pct;
    }

    // Live synchronized equation ribbon
    const eq = this.host.active?.equation?.(this.host.t, this.store.s, meta) ?? null;
    if (!eq) {
      if (!this.eqBar.classList.contains("empty")) this.eqBar.classList.add("empty");
    } else {
      if (this.eqBar.classList.contains("empty")) this.eqBar.classList.remove("empty");
      if (eq.label !== this.lastEqLbl) {
        this.lastEqLbl = eq.label;
        this.eqLbl.textContent = eq.label;
      }
      if (eq.html !== this.lastEqHtml) {
        this.lastEqHtml = eq.html;
        this.eqMath.innerHTML = eq.html;
        if (this.eqMath.scrollWidth > this.eqMath.clientWidth + 1) {
          const hot = this.eqMath.querySelector(".hot") as HTMLElement | null;
          if (hot) {
            const left = hot.offsetLeft - this.eqMath.offsetLeft - Math.max(0, (this.eqMath.clientWidth - hot.offsetWidth) / 2);
            this.eqMath.scrollLeft = Math.max(0, left);
          }
        } else {
          this.eqMath.scrollLeft = 0;
        }
      }
    }

    if (this.host.active?.id === "moe-cube") {
      const objStepKey = `${st.step >= 5 ? "down" : "up"}:${this.store.s.preset}:${this.store.s.after}:${this.store.s.R}:${this.store.s.dcut}:${this.store.s.opts["moe-cube.scale"] ?? "full"}`;
      if (objStepKey !== this.lastObjStepKey) {
        this.lastObjStepKey = objStepKey;
        const objs = this.host.active.objects?.(this.store.s, meta) ?? [];
        const listBtns = this.capObjs.querySelector(".obj-list")?.querySelectorAll<HTMLButtonElement>(".obj-btn");
        listBtns?.forEach((btn, idx) => {
          const lbl = objs[idx]?.label;
          if (lbl && btn.textContent !== lbl) btn.textContent = lbl;
        });
        const tokRange = this.moeTokenRange();
        const rangeEl = this.capObjs.querySelector<HTMLElement>(".obj-tok-range");
        if (rangeEl && rangeEl.textContent !== tokRange.rangeText) rangeEl.textContent = tokRange.rangeText;
        const tokIn = this.capObjs.querySelector<HTMLInputElement>(".obj-tok-num");
        if (tokIn) {
          tokIn.setAttribute("max", String(tokRange.maxIdx));
          tokIn.setAttribute("aria-label", tokRange.ariaLabel);
          const raw = tokIn.value.trim();
          const curVal = Number(raw);
          if (raw === "" || !Number.isInteger(curVal) || curVal < 0) {
            tokIn.value = "0";
          } else if (curVal > tokRange.maxIdx) {
            tokIn.value = String(tokRange.maxIdx);
          }
          tokIn.removeAttribute("aria-invalid");
        }
      }
    } else {
      this.lastObjStepKey = "";
    }

    this.refreshInspector();

    // Throttle perf readout to 250ms
    const now = performance.now();
    if (this.engine && now - this.lastPerfUpdate > 250) {
      this.lastPerfUpdate = now;
      this.perf.textContent = `${this.engine.fps.toFixed(0)} fps · ${this.engine.frameMs.toFixed(1)} ms/frame · ${this.engine.drawCalls} calls`;
    }
  }

  private refreshInspector() {
    // Live-refresh pinned & hovered inspectors whenever timeline step, visit, or active micro tileY changes
    let inspChanged = false;
    if (this.pinned?.field && this.pinned.index !== undefined) {
      const pinClockKey = this.clockKeyFor(this.pinned);
      if (pinClockKey !== this.lastPinClockKey) {
        this.lastPinClockKey = pinClockKey;
        if (this.refreshTrackedSlot("pinned")) inspChanged = true;
      }
    }
    if (this.hovered?.field && this.hovered.index !== undefined) {
      const hoverClockKey = this.clockKeyFor(this.hovered);
      if (hoverClockKey !== this.lastHoverClockKey) {
        this.lastHoverClockKey = hoverClockKey;
        if (this.refreshTrackedSlot("hovered")) inspChanged = true;
      }
    }
    if (inspChanged) this.renderInspector();
  }

  private clockKeyFor(info: InspectInfo): string {
    const plan = this.host.plan;
    const st = stepAt(plan, this.host.t);
    let subKey = "";
    if (this.host.active?.id === "moe-cube" && info.field === "micro") {
      const lRaw = Number(this.store.opt("moe-cube", "layer", "3"));
      const lNum = Number.isInteger(lRaw) && lRaw >= 0 && lRaw < 24 ? lRaw : 3;
      const fm = layerFormat(lNum, this.host.round.cfg);
      subKey = `:${moeTileStateAt(plan, this.host.t, fm).tileY}`;
    }
    return `${this.host.active?.id ?? ""}:${st.step}:${st.visit?.visit ?? -1}:${info.field ?? ""}:${info.index ?? -1}${subKey}`;
  }

  private refreshTrackedSlot(slot: "pinned" | "hovered"): boolean {
    const cur = slot === "pinned" ? this.pinned : this.hovered;
    if (!cur?.field || cur.index === undefined) return false;
    const fresh = this.host.describeField(cur.field, cur.index);
    if (fresh) {
      const updated: InspectInfo = { ...fresh, field: cur.field, index: cur.index };
      if (slot === "pinned") this.pinned = updated;
      else this.hovered = updated;
      return true;
    }
    if (slot === "pinned") {
      this.pinned = null;
      this.engine?.pin(null);
      if (this.store.s.pinKey) this.store.set({ pinKey: undefined });
    } else {
      this.hovered = null;
    }
    return true;
  }

  /** Apply a serialized `#pin=field:index` selector across 3D BoxFields and WebGL-fallback hosts. */
  applyPinKey(pinKey: string | undefined) {
    if (!pinKey) {
      if (this.pinned) {
        this.engine?.pin(null);
        this.inspect(null, true);
      }
      return;
    }
    const parts = pinKey.split(":");
    const field = parts.length === 2 ? parts[0]! : "";
    const idx = parts.length === 2 ? Number(parts[1]) : Number.NaN;
    if (!field || !Number.isInteger(idx) || idx < 0) {
      this.engine?.pin(null);
      this.inspect(null, true);
      if (this.store.s.pinKey) this.store.set({ pinKey: undefined });
      return;
    }
    if (this.pinned?.field === field && this.pinned?.index === idx) return;
    const hit = this.engine?.pinByName(field, idx);
    const info = hit?.info ?? this.host.describeField(field, idx);
    if (info) {
      this.inspect({ ...info, field, index: idx }, true);
    } else {
      this.engine?.pin(null);
      this.inspect(null, true);
      if (this.store.s.pinKey) this.store.set({ pinKey: undefined });
    }
  }

  inspect(info: InspectInfo | null, pin = false) {
    const sameAsPinned =
      !pin &&
      !!info?.field &&
      info.index !== undefined &&
      this.pinned?.field === info.field &&
      this.pinned?.index === info.index;
    if (sameAsPinned) {
      this.hovered = null;
      this.lastHoverClockKey = "";
    } else if (pin) {
      this.pinned = info;
      this.lastPinClockKey = "";
      this.hovered = null;
      this.lastHoverClockKey = "";
      const nextPinKey = info?.field && info.index !== undefined ? `${info.field}:${info.index}` : undefined;
      if (this.store.s.pinKey !== nextPinKey) this.store.set({ pinKey: nextPinKey });
    } else {
      this.hovered = info;
      this.lastHoverClockKey = "";
    }
    this.renderInspector();
  }

  private renderInspector() {
    const show = this.hovered ?? this.pinned;
    if (!show) {
      this.lastInspMarkup = "";
      this.appRoot.classList.remove("insp-open");
      this.inspEl.classList.add("empty");
      this.inspEl.classList.remove("pinned");
      this.inspEl.innerHTML = "";
      this.host.invalidateBlockers();
      return;
    }
    this.appRoot.classList.add("insp-open");
    const isPinned = !this.hovered && !!this.pinned;
    const markup = buildInspectorMarkup(show, isPinned);
    this.inspEl.classList.remove("empty");
    this.inspEl.classList.toggle("pinned", isPinned);
    if (markup === this.lastInspMarkup) return;

    let focusSelector: string | null = null;
    const active = typeof document !== "undefined" ? (document.activeElement as HTMLElement | null) : null;
    if (active && this.inspEl.contains(active)) {
      if (active.classList.contains("insp-close")) focusSelector = ".insp-close";
      else if (active.dataset.iact !== undefined) focusSelector = `button[data-iact="${active.dataset.iact}"]`;
    }

    this.lastInspMarkup = markup;
    this.inspEl.innerHTML = markup;
    if (focusSelector) {
      const restore =
        this.inspEl.querySelector<HTMLElement>(focusSelector) ??
        this.inspEl.querySelector<HTMLElement>('button[data-iact="0"]') ??
        this.inspEl.querySelector<HTMLElement>(".insp-close");
      restore?.focus({ preventScroll: true });
    }
    this.host.invalidateBlockers();
  }

  get pinnedInfo() {
    return this.pinned;
  }

  dispose() {
    for (const fn of this.cleanups) fn();
    this.cleanups = [];
  }
}
