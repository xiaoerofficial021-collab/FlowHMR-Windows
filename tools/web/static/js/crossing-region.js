import { $, show } from "./utils.js";
import { message as m, setText } from "./i18n.js";
import { videoLayout } from "./preview-overlay.js";

// Ignore starts in the bars. Once captured, a drag can reach every image edge.
export function regionPoint(x, y, { ox, oy, width, height }, clamp = false) {
  const u = (x - ox) / width, v = (y - oy) / height;
  if (!clamp && (u < 0 || u > 1 || v < 0 || v > 1)) return null;
  return [Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v))];
}

export function dragRegion([x, y], [u, v], { width, height }) {
  if (Math.abs(u - x) * width < 3 || Math.abs(v - y) * height < 3) return null;
  return [Math.min(x, u), Math.min(y, v), Math.max(x, u), Math.max(y, v)];
}

// Like the trim range, this belongs to one source, never to generation preferences.
export function initCrossingRegion({ video, canvas, clock, refreshOverlay, syncControls }) {
  const toggle = $("optCrossing"), button = $("crossingDraw"), clear = $("crossingClear");
  const enabled = () => !toggle.disabled && toggle.getAttribute("aria-checked") === "true";
  let editable = false, editing = false, region = null, drag = null;

  function sync() {
    // Seeking to the opening can temporarily drop readyState to HAVE_METADATA.
    const ready = clock.ready && video.readyState >= 1 && !video.error && !!video.videoWidth;
    const visible = editable && enabled() && (ready || !!region);
    if (!visible || !ready) editing = false;
    if (!editing && drag) {
      if (canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
      drag = null;
    }
    show("crossingRegion", visible);
    show(clear, !!region && !editing);
    button.disabled = !ready;
    setText(button, m(editing ? "common.cancel" : region ? "crossing.redraw" : "crossing.draw"));
    setText($("crossingRegionHint"), m(editing ? "crossing.drag" : "crossing.region_hint"));
    canvas.classList.toggle("selecting-region", editing);
    syncControls();
    refreshOverlay();
  }

  function cancel() { editing = false; sync(); }
  function reset(value = null) { region = value; cancel(); }
  clear.addEventListener("click", () => reset());
  button.addEventListener("click", () => {
    if (editing) return cancel();
    video.pause();
    // SAM 2.1 seeds the full source before prepared tracks are trimmed.
    video.currentTime = Math.min(video.duration, clock.timeOf(0.5));
    editing = true;
    sync();
    canvas.scrollIntoView({ block: "nearest" });
  });

  function point(event, layout, clamp) {
    const bounds = canvas.getBoundingClientRect();
    return regionPoint((event.clientX - bounds.left) * canvas.clientWidth / bounds.width,
      (event.clientY - bounds.top) * canvas.clientHeight / bounds.height, layout, clamp);
  }
  canvas.addEventListener("pointerdown", (event) => {
    if (!editing || drag || event.button !== 0 || !event.isPrimary) return;
    const layout = videoLayout(video);
    const start = layout && point(event, layout, false);
    if (!start) return;
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, start, box: null };
  });
  function move(event) {
    if (event.pointerId !== drag?.id) return;
    const layout = videoLayout(video);
    if (!layout) return cancel();
    drag.box = dragRegion(drag.start, point(event, layout, true), layout);
    if (event.type === "pointerup") {
      if (drag.box) region = drag.box;
      cancel();
    } else refreshOverlay();
  }
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", move);
  for (const event of ["pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(event, (e) => { if (e.pointerId === drag?.id) cancel(); });
  }
  window.addEventListener("keydown", (e) => { if (editing && e.key === "Escape") cancel(); });
  window.addEventListener("blur", () => { if (editing) cancel(); });
  video.addEventListener("play", () => { if (editing && !video.paused) cancel(); });
  for (const event of ["loadeddata", "flowhmr:clockready", "emptied", "error"]) video.addEventListener(event, sync);
  // Also handles programmatic changes when the model, defaults or job change.
  new MutationObserver(sync).observe(toggle, { attributeFilter: ["aria-checked", "disabled"] });

  return {
    reset,
    setEditable(value) { if (value !== editable) { editable = value; sync(); } },
    read: () => enabled() ? region : null,
    get editing() { return editing; },
    draw(ctx, { ox, oy, width, height }, frame) {
      if (!editing && (!region || !editable || !video.paused || !enabled() || frame !== 0)) return;
      const [x, y, u, v] = drag?.box ?? region ?? [0, 0, 1, 1];
      ctx.save();
      ctx.strokeStyle = "#ffb454";
      ctx.lineWidth = 2;
      ctx.shadowColor = "#000";
      ctx.shadowBlur = 3;
      if (!drag?.box) ctx.setLineDash([6, 3]);
      ctx.strokeRect(ox + x * width, oy + y * height, (u - x) * width, (v - y) * height);
      ctx.restore();
    },
  };
}
