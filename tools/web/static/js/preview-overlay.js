// Source frames are absolute, while the two coordinate arrays are track-relative.
const edges = [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [0, 6], [1, 7], [6, 7],
  [6, 8], [8, 10], [7, 9], [9, 11]];

// The browser exposes the displayed orientation in videoWidth/videoHeight.
// All boxes use the image inside object-fit: contain, excluding any bars.
export function videoLayout({ clientWidth: cw, clientHeight: ch, videoWidth: vw, videoHeight: vh }) {
  if (!vw || !vh || !cw || !ch) return null;
  const s = Math.min(cw / vw, ch / vh);
  const width = vw * s, height = vh * s;
  return { s, ox: (cw - width) / 2, oy: (ch - height) / 2, width, height };
}

export function overlayMatches(data, video) {
  return data?.fps === 30 && data.image_size_hw?.[0] === video.videoHeight &&
    data.image_size_hw?.[1] === video.videoWidth && data.observed?.length === data.end - data.start + 1;
}

export function drawPose(ctx, layout, data, frame) {
  const index = frame - data.start;
  const observed = data.observed[index];
  if (!observed?.some(Boolean)) return;
  const projected = data.projected?.[index];
  const [height, width] = data.image_size_hw;
  const { s, ox, oy } = layout;
  // Work in original image pixels. Limit thinning in the narrow sidebar.
  const unit = Math.max(0.38 / s, Math.max(height, width) / 1280);
  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(s, s);
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.lineCap = ctx.lineJoin = "round";

  function stroke(color, size) {
    ctx.strokeStyle = color;
    ctx.lineWidth = size * unit;
    ctx.stroke();
  }
  function dots(points, radius) {
    ctx.beginPath();
    for (const p of points) {
      if (!p) continue;
      ctx.moveTo(p[0] + radius * unit, p[1]);
      ctx.arc(...p, radius * unit, 0, Math.PI * 2);
    }
  }
  // A normal generation may have 2D observations but no paired camera.
  // Use white links on those frames. Teal always denotes a real projection.
  const hasProjection = projected?.some(Boolean);
  const links = hasProjection ? projected : observed;
  ctx.beginPath();
  for (const [a, b] of edges) {
    if (!links[a] || !links[b]) continue;
    ctx.moveTo(...links[a]);
    ctx.lineTo(...links[b]);
  }
  stroke("rgba(12,25,36,.83)", hasProjection ? 10 : 8);
  stroke(hasProjection ? "#2ff3ce" : "#fff", hasProjection ? 5 : 4);
  if (hasProjection) {
    dots(projected, 7);
    ctx.fillStyle = "#2ff3ce";
    ctx.fill();
    stroke("#122b35", 2.6);
  }
  dots(observed, 9);
  stroke("#132732", 7);
  stroke("#fff", 4);
  ctx.restore();
}

// Camera recovery can finish while the same job stays open. Invalidate both
// the displayed data and outstanding requests on a job or revision change.
export function createOverlayLoader(fetchPose, display) {
  let key = null, pending = null;
  return async (job) => {
    const people = job?.scene?.people ?? [job];
    const next = job?.status === "done" && job.has_preview_video && !job.has_annotated_video
      ? JSON.stringify([job.id, job.camera_revision, people.map(p => p.id)]) : null;
    if (key === next) return;
    key = next;
    pending?.abort();
    display([]);
    if (!key) return;
    const controller = pending = new AbortController();
    const data = await Promise.all(people.map(p => fetchPose(p.id, controller.signal).catch(() => null)));
    if (!controller.signal.aborted) display(data.filter(Boolean));
  };
}
