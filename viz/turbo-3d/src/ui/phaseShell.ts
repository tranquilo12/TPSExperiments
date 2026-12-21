import type { SceneHost } from "../core/host";
import { phaseStatePatch, type Key, type State, type Store } from "../core/state";
import {
  CAKE_SLICES, PHASES, getPhase, getPhaseLens, getPhaseState, nextPhaseForSlice,
  type PhaseLensSpec, type PhaseSpec, type PhaseStateOption,
} from "../data/phases";
import { STEP_NAMES, stepAt } from "../data/telemetry";
import type { SceneModule } from "../scenes/types";
import { sanitizeInspectorInlineHtml, seg, type Hud } from "./hud";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}

function button(text: string, action: () => void, title = text) {
  const b = el("button", "", text);
  b.type = "button";
  b.title = title;
  b.setAttribute("aria-label", title);
  b.addEventListener("click", action);
  return b;
}

function range(label: string, step: string, change: (value: number) => void) {
  const input = el("input");
  input.type = "range";
  input.min = "0";
  input.max = "1";
  input.step = step;
  input.setAttribute("aria-label", label);
  input.addEventListener("input", () => change(Number(input.value)));
  return input;
}

function setText(node: HTMLElement, text: string) {
  if (node.textContent !== text) node.textContent = text;
}

export class PhaseShell {
  private top = el("header", "phase-top");
  private steps = el("nav", "phase-steps");
  private map = el("nav", "cake-map");
  private backdrop = el("div", "phase-backdrop");
  private card = el("aside", "phase-card");
  private drawer = button("Card", () => this.toggleDrawer(), "Phase card");
  private fold = button("–", () => this.toggleFold(), "Collapse phase card");
  private projection = button("", () => this.store.set({ proj: this.store.s.proj === "persp" ? "ortho" : "persp" }), "Change projection (O)");
  private theme = button("", () => this.store.set({ theme: this.store.s.theme === "light" ? "dark" : "light" }), "Change theme (T)");
  private number = el("strong");
  private badge = el("span");
  private title = el("h2");
  private question = el("p");
  private compare!: ReturnType<typeof seg<string>>;
  private metrics = el("div", "phase-metrics");
  private summary = el("p", "phase-summary");
  private flow = el("div", "phase-tokflow");
  private lenses = el("div", "phase-lenses");
  private controls = el("div", "phase-ctls");
  private syncControls: ((s: State) => void)[] = [];
  private more = el("details", "phase-more");
  private eqLabel = el("div", "phase-eq-lbl");
  private eqMath = el("div", "phase-eq-math");
  private evidence = el("p");
  private views = el("div", "phase-views");
  private objects = el("div", "phase-objects");
  private foot = el("footer", "phase-foot");
  private play = el("div", "phase-play");
  private playBtn = button("", () => {
    const { playing } = this.store.s;
    this.store.set({ playing: !playing, tMs: playing ? this.host.t : undefined });
  }, "Play or pause (Space)");
  private step = el("span", "phase-step");
  private time = el("span", "phase-time");
  private scrub = range("Round time", "0.0005", (fraction) => {
    const [a, b] = this.host.window;
    this.store.set({ playing: false, tMs: a + fraction * (b - a) });
  });
  private lastT = NaN;
  private lastHtml = "";
  private lastObjectStep = -1;

  constructor(
    root: HTMLElement,
    private store: Store,
    private host: SceneHost,
    private hud: Hud,
    private onLayoutChange: () => void,
  ) {
    this.steps.setAttribute("aria-label", "Guided phases");
    for (const p of PHASES) {
      const b = button(String(p.id), () => store.applyPhase(p.id), `${p.id} ${p.shortTitle}`);
      b.append(el("span", "", " " + p.shortTitle));
      b.dataset.phase = String(p.id);
      this.steps.append(b);
    }
    this.drawer.className = "phase-drawer";
    this.drawer.setAttribute("aria-expanded", "false");
    const share = button("Share", () => void hud.copyShareLink(share), "Copy phase link");
    const sandbox = button("Full Sandbox", () => store.setMode("sandbox"), "Full Sandbox (S)");
    sandbox.dataset.modeSwitch = "sandbox";
    this.top.append(el("strong", "phase-brand", "Inkling-2-Mini · M3 Max"), this.steps, this.drawer,
      this.projection, this.theme, share, button("?", () => hud.toggleHelp(true), "Keyboard shortcuts"), sandbox);
    this.map.setAttribute("role", "navigation");
    this.map.setAttribute("aria-label", "Whole-round architecture map");
    for (const slice of CAKE_SLICES) {
      if (slice !== CAKE_SLICES[0]) this.map.append(el("span", "", "→"));
      const b = button(slice.label, () => store.applyPhase(nextPhaseForSlice(slice.id, store.s.phase)), slice.description);
      b.className = "cake-slice";
      b.dataset.slice = slice.id;
      b.setAttribute("aria-label", slice.label);
      this.map.append(b);
    }

    this.backdrop.addEventListener("click", () => this.closeDrawer());
    this.fold.className = "phase-fold";
    this.fold.setAttribute("aria-expanded", "true");
    const head = el("div", "phase-head");
    head.append(this.number, this.badge, this.fold);
    this.card.setAttribute("aria-label", "Phase comparison");
    this.lenses.setAttribute("role", "tablist");
    this.lenses.setAttribute("aria-label", "Phase lenses");
    this.more.append(el("summary", "", "Equation, evidence & inspect"), this.eqLabel, this.eqMath,
      this.evidence, el("strong", "", "Camera"), this.views, el("strong", "", "Inspect"), this.objects);
    this.card.append(head, this.title, this.question, this.metrics, this.summary, this.flow,
      this.lenses, this.controls, this.more, this.foot);

    this.play.append(this.playBtn, button("‹", () => hud.step(-1), "Previous step"), this.step,
      button("›", () => hud.step(1), "Next step"), this.scrub, this.time);
    root.append(this.top, this.map, this.backdrop, this.card, this.play);
    this.onState(store.s, null);
  }

  private buildPhase(p: PhaseSpec) {
    this.number.textContent = `PHASE ${p.id} / ${PHASES.length}`;
    this.badge.textContent = p.sessionBadge;
    this.title.textContent = p.title;
    this.question.textContent = p.question;
    this.card.scrollTop = 0;
    this.more.open = false;
    for (const b of this.steps.querySelectorAll("button")) {
      if (Number(b.dataset.phase) === p.id) b.setAttribute("aria-current", "step");
      else b.removeAttribute("aria-current");
    }

    this.compare?.el.remove();
    this.compare = seg("Compare runs", p.states.map(st => ({ v: st.id, label: st.shortLabel, title: st.label })),
      side => this.store.applyPhase(p.id, side, this.store.s.phaseLens));
    this.compare.el.classList.add("phase-compare");
    this.compare.el.querySelectorAll("button").forEach((b, i) => {
      const st = p.states[i]!;
      b.dataset.tone = st.tone ?? "neutral";
      b.setAttribute("aria-label", st.label);
    });
    this.card.insertBefore(this.compare.el, this.metrics);
    this.lenses.textContent = "";
    for (const lens of p.lenses) {
      const b = button(lens.label, () => this.store.applyPhase(p.id, this.store.s.phaseSide, lens.id));
      b.setAttribute("role", "tab");
      b.dataset.lens = lens.id;
      b.addEventListener("keydown", e => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
        e.preventDefault();
        e.stopPropagation();
        const tabs = this.lenses.querySelectorAll("button");
        const i = p.lenses.indexOf(lens);
        const next = e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1
          : (i + (e.key === "ArrowLeft" ? -1 : 1) + tabs.length) % tabs.length;
        tabs[next]!.focus();
        tabs[next]!.click();
      });
      this.lenses.append(b);
    }
    const prev = button("← Prev", () => this.store.applyPhase(getPhase(p.id - 1).id), "Previous phase");
    prev.disabled = p.id === 1;
    const next = p.id === PHASES.length
      ? button("Full Sandbox →", () => this.store.setMode("sandbox"))
      : button("Next Phase →", () => this.store.applyPhase(getPhase(p.id + 1).id));
    this.foot.textContent = "";
    this.foot.append(prev, el("span", "", `${p.id} / ${PHASES.length}`), next);
  }

  private updateComparison(p: PhaseSpec, st: PhaseStateOption) {
    this.compare.set(st.id);
    this.map.dataset.tone = st.rejected ? "crimson" : st.tone === "ochre" ? "ochre" : "teal";
    this.map.querySelectorAll("button").forEach((b, i) => {
      b.classList.toggle("active", p.activeSlices.includes(CAKE_SLICES[i]!.id));
    });
    this.metrics.textContent = "";
    this.metrics.dataset.tone = st.tone ?? "neutral";
    for (const m of st.metrics) {
      const row = el("div");
      const value = el("strong", "", m.value);
      if (m.delta) value.append(el("span", "phase-delta", " " + m.delta));
      if (m.tone) value.dataset.tone = m.tone;
      row.append(el("span", "", m.label), value, el("span", "m", m.kind));
      this.metrics.append(row);
    }
    this.summary.textContent = st.summary;
    this.evidence.textContent = st.evidenceNote;
    this.hud.announce(`Phase ${p.id}. ${p.title}. ${st.label}. ${st.metrics[0]?.value ?? ""}`);
  }

  private updateFlow(lens: PhaseLensSpec) {
    this.flow.hidden = !lens.showTokenFlow;
    if (this.flow.hidden) return;
    const { verification: v, draft, activeWidth, activeTreeRows } = this.host.round;
    if (!v) {
      this.flow.textContent = "No verification result for these settings.";
      return;
    }
    const path = draft.drafterInvoked
      ? `${activeWidth - 1} drafts → ${activeTreeRows - 1} retained / ${activeWidth - activeTreeRows} pruned → ${v.acceptedDraftIds.length} matched +1 bonus`
      : "No drafts → 1 target token";
    this.flow.textContent = `Example · ${path} → ${v.emitted.length} emitted`;
    this.flow.append(el("code", "", v.emitted.map(token => token.text).join(" ")));
  }

  private buildControls(lens: PhaseLensSpec) {
    for (const b of this.lenses.querySelectorAll("button")) {
      const selected = b.dataset.lens === lens.id;
      b.setAttribute("aria-selected", String(selected));
      b.tabIndex = selected ? 0 : -1;
    }
    this.controls.textContent = "";
    this.syncControls = [];
    for (const id of lens.controls ?? []) {
      if (id === "explode") {
        const label = el("label", "", "Explode");
        const readout = el("span");
        const input = range("Explode", "0.01", explode => this.store.set({ explode }));
        label.append(input, readout);
        this.controls.append(label);
        this.syncControls.push(s => {
          input.value = String(s.explode);
          readout.textContent = `${Math.round(s.explode * 100)}%`;
        });
        continue;
      }
      if (id === "dcut") {
        const group = seg("D-Cut", [
          { v: "off", label: "Off" }, { v: "0.25", label: "0.25" }, { v: "0.20", label: "0.20" },
        ] as const, dcut => this.store.set({ dcut }));
        this.controls.append(el("span", "", "D-Cut"), group.el);
        this.syncControls.push(s => group.set(s.dcut));
        continue;
      }
      const [label, key, values] = ({
        "moe-scale": ["Scale", "moe-cube.scale", [["toy", "Toy 2×3"], ["full", "128-expert"]]],
        "attn-layer": ["Layer", "attn-pack.layer", [["3", "L3 sliding"], ["6", "L6 pass 2–3"], ["5", "L5 global"]]],
        "packed-keys": ["Keys", "packed-attn.keys", [["64", "64"], ["512", "512"], ["1024", "1,024"], ["4096", "4,096"]]],
      } as const)[id];
      const group = seg<string>(label, values.map(([v, label]) => ({ v, label })), value => {
        const opts = { ...this.store.s.opts, [key]: value };
        if (id === "attn-layer") opts["attn-pack.pass"] = value === "6" ? "2" : "1";
        this.store.set({ opts, tMs: undefined });
      });
      this.controls.append(group.el);
      this.syncControls.push(s => group.set(s.opts[key] ?? ""));
    }
  }

  setScene(mod: SceneModule) {
    this.views.textContent = "";
    mod.views.forEach((v, i) => {
      const b = button(v.name, () => this.hud.selectView(i));
      this.views.append(b);
    });
    this.syncViews();
    this.lastT = NaN;
    this.lastObjectStep = -1;
    this.frame();
  }

  private syncViews() {
    this.views.querySelectorAll("button").forEach((b, i) => {
      b.setAttribute("aria-pressed", String(i === (this.store.s.viewIdx ?? 0)));
    });
  }

  onState(s: State, changed: Set<Key> | null) {
    if (s.mode !== "phase") {
      if (this.isDrawerOpen()) this.closeDrawer();
      return;
    }
    const all = !changed || changed.has("mode");
    const phaseChanged = all || changed.has("phase");
    const lensChanged = phaseChanged || changed.has("phaseLens");
    const sideChanged = phaseChanged || changed.has("phaseSide");
    const p = getPhase(s.phase);
    const lens = getPhaseLens(p, s.phaseLens);
    if (phaseChanged) this.buildPhase(p);
    if (sideChanged) this.updateComparison(p, getPhaseState(p, s.phaseSide));
    if (lensChanged) this.buildControls(lens);
    if (lensChanged || sideChanged || changed.has("opts") || changed.has("explode") || changed.has("dcut")) {
      for (const sync of this.syncControls) sync(s);
    }
    if (all || changed.has("proj")) this.projection.textContent = s.proj === "persp" ? "Iso" : "3D";
    if (all || changed.has("theme")) this.theme.textContent = s.theme === "dark" ? "Light" : "Dark";
    if (all || changed.has("playing")) {
      this.playBtn.textContent = s.playing ? "❚❚" : "▶";
      this.playBtn.setAttribute("aria-label", s.playing ? "Pause timeline" : "Play timeline");
    }
    if (all || changed.has("viewIdx")) this.syncViews();
    if (all || [...changed].some(k => !["playing", "tMs", "pinKey", "explode", "theme", "proj", "speed", "viewIdx"].includes(k))) {
      this.updateFlow(lens);
      this.lastObjectStep = -1;
      this.lastT = NaN;
      // The phase metrics describe the paired run even if a URL or control changes its inputs.
      const ref = phaseStatePatch(p.id, s.phaseSide, lens.id);
      const custom = (["R", "workload", "dcut", "attn", "shortlist", "l2023"] as const).some(k => s[k] !== ref[k]);
      this.metrics.classList.toggle("reference", custom);
    }
  }

  frame() {
    const { active, t, plan, window: [a, b] } = this.host;
    const s = this.store.s;
    if (s.mode !== "phase" || active?.id !== s.scene || this.lastT === t) return;
    this.lastT = t;
    const meta = this.host.metaCtx();
    const { step } = stepAt(plan, t);
    const name = active.phaseLabel?.(t, s, meta) ?? STEP_NAMES[step]!;
    if (this.step.title !== name) this.step.textContent = this.step.title = name;
    setText(this.time, `${t.toFixed(2)} / ${plan.total.toFixed(2)} ms`);
    const value = String(Math.round(2000 * (t - a) / Math.max(1e-6, b - a)) / 2000);
    if (this.scrub.value !== value) this.scrub.value = value;
    const eq = active.equation?.(t, s, meta);
    setText(this.eqLabel, eq?.label ?? "");
    if (this.lastHtml !== (eq?.html ?? "")) {
      this.lastHtml = eq?.html ?? "";
      this.eqMath.innerHTML = sanitizeInspectorInlineHtml(this.lastHtml);
    }
    const objectStep = active.id === "moe-cube" && step >= 5 ? 1 : 0;
    if (this.lastObjectStep !== objectStep) {
      this.lastObjectStep = objectStep;
      this.objects.textContent = "";
      for (const obj of active.objects?.(s, meta) ?? []) {
        this.objects.append(button(obj.label, () => {
          this.hud.pinObject(obj.field, obj.index);
          if (this.isDrawerOpen()) this.closeDrawer();
        }));
      }
    }
  }

  private toggleFold() {
    const folded = this.card.classList.toggle("folded");
    this.fold.textContent = folded ? "+" : "–";
    this.fold.title = folded ? "Expand phase card" : "Collapse phase card";
    this.fold.setAttribute("aria-expanded", String(!folded));
    this.fold.setAttribute("aria-label", this.fold.title);
    this.onLayoutChange();
  }

  isFolded() { return this.card.classList.contains("folded"); }
  isDrawerOpen() { return this.card.classList.contains("open"); }
  closeDrawer() { this.toggleDrawer(false); }

  toggleDrawer(open = !this.isDrawerOpen()) {
    this.card.classList.toggle("open", open);
    this.backdrop.classList.toggle("open", open);
    this.drawer.setAttribute("aria-expanded", String(open));
    if (open && this.card.closest(".hud-hidden")) this.hud.toggleChrome();
    if (open) this.fold.focus();
    else this.drawer.focus();
    this.onLayoutChange();
  }

  dispose() {
    for (const node of [this.top, this.map, this.card, this.backdrop, this.play]) node.remove();
  }
}
