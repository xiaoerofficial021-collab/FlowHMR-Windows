import { message as m, setAttr, setText } from "./i18n.js";
// The coordinates stay in the source frame, independently of the orbit camera.
// Head motion is shown as a single cross-axis and nose direction, not a face rig.
const colors = ["#ffbd69", "#6ee7ff", "#acff8d", "#e2b3ff", "#ff9ab5"];
const border = "rgba(10,22,35,.86)";
const valid = p => p?.length === 2 && p.every(Number.isFinite);

export function detailControls(legend, refresh) {
  const layers = { head: true, hands: true };
  const tags = [];
  if (!legend) return { layers, sync() {} };
  for (const [key,name,description] of [
    ["head",m("capture.head"),m("capture.head_help")],
    ["hands",m("capture.hands"),m("capture.hands_help")]
  ]) {
    const label = document.createElement("label");
    const check = document.createElement("input");
    label.className = "hidden";
    setAttr(label, "title", description);
    label.style.cssText = "align-items:center;gap:3px;white-space:nowrap";
    check.id = key === "head" ? "previewHeadLines" : "previewHandLines";
    check.type = "checkbox";
    check.setAttribute("aria-controls","previewCanvas");
    setAttr(check, "aria-label", name);
    const pref = "flowhmr-preview-lines-"+key;
    try { layers[key] = localStorage.getItem(pref) !== "off"; } catch { /* default enabled */ }
    check.checked = layers[key];
    check.addEventListener("change", () => {
      layers[key] = check.checked;
      try { localStorage.setItem(pref,check.checked ? "on" : "off"); } catch { /* session only */ }
      refresh();
    });
    const caption = document.createElement("span");
    setText(caption, name);
    label.append(check, caption);
    legend.append(label);
    tags.push([key,label]);
  }
  return { layers, sync(items) {
    for (const [key,label] of tags) {
      const present = items.some(data => key === "head" ? data.details?.head?.some(Boolean) :
        (data.details?.left?.some(Boolean) || data.details?.right?.some(Boolean)));
      label.classList.toggle("hidden", !present);
      label.style.display = present ? "inline-flex" : "none";
    }
  }};
}

export function drawDetail(ctx, detail, index, unit, layers) {
  if (!detail || index < 0) return;
  function line(links, color, width) {
    ctx.beginPath();
    let count = 0;
    for (const [a,b] of links) {
      if (!valid(a) || !valid(b)) continue;
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      count++;
    }
    if (!count) return;
    ctx.strokeStyle = border;
    ctx.lineWidth = (width+2.5)*unit;
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = width*unit;
    ctx.stroke();
  }
  function nodes(points,color,radius) {
    ctx.beginPath();
    for (const p of points) if (valid(p)) {
      ctx.moveTo(p[0]+radius*unit,p[1]);
      ctx.arc(...p,radius*unit,0,Math.PI*2);
    }
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = border;
    ctx.lineWidth = 1.4*unit;
    ctx.stroke();
  }
  if (layers?.head !== false) {
    const row = detail.head?.[index];
    if (row) {
      const [nose,eyeA,eyeB,earA,earB,neck] = row;
      const [a,b] = valid(earA) && valid(earB) ? [earA,earB] : [eyeA,eyeB];
      if (valid(a) && valid(b)) {
        const center = [(a[0]+b[0])*.5,(a[1]+b[1])*.5];
        line([[neck,center],[a,b]],"#ffdb7e",3.1);
        line([[center,nose]],"#fff4ce",3.4);
        nodes([a,b,neck,center],"#ffdb7e",4.6);
        nodes([nose],"#fff4ce",5.2);
      } else if (valid(nose) && valid(neck)) {
        line([[neck,nose]],"#ffdb7e",3.1);
        nodes([neck,nose],"#ffdb7e",4.6);
      }
    }
  }
  if (layers?.hands === false) return;
  for (const list of [detail.left, detail.right]) {
    const p = list?.[index];
    if (!valid(p?.[0]) || p.length !== 21) continue;
    line([[p[0],p[5]],[p[5],p[9]],[p[9],p[13]],[p[13],p[17]],[p[17],p[0]]],"#dceef9",2.2);
    for (let digit=0; digit<5; digit++) {
      const j=1+digit*4;
      const links=[[p[j],p[j+1]],[p[j+1],p[j+2]],[p[j+2],p[j+3]]];
      if (digit===0) links.unshift([p[0],p[1]]);
      line(links,colors[digit],2.6);
      nodes(p.slice(j,j+3),colors[digit],2.9);
      nodes([p[j+3]],colors[digit],3.6);
    }
    nodes([p[0]],"#fff",4.4);
  }
}
