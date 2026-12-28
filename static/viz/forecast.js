// Historical score backtests. The SVG and its readout use the same rows as the export.
(() => {
  "use strict";
  const ink = "#1a293b", muted = "#51657a", grid = "#dce4eb";
  const colors = {observed: ink, persistent: "#b31526", hist_mean: "#007b76"};
  const methods = ["persistent", "hist_mean"];
  const series = ["observed", ...methods];
  const dash = {observed: "none", persistent: "7 4", hist_mean: "2 4"};
  const valid = Number.isFinite;
  const fmt = (v, digits = 3) => valid(v) ? v.toFixed(digits) : "—";
  const stamp = s => s.slice(5).replace("T", " ");
  const clamp = (value, lo, hi) => Math.max(lo, Math.min(value, hi));

  function svgNode(parent, name, attrs, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, val);
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  }
  function label(parent, x, y, text, fill = muted, anchor = "start", size = 11, weight = 500) {
    return svgNode(parent, "text", {x, y, fill, "text-anchor": anchor,
      "font-size": size, "font-weight": weight}, text);
  }
  function line(parent, x1, y1, x2, y2, stroke = grid, width = 1, pattern = "none") {
    svgNode(parent, "line", {x1, y1, x2, y2, stroke, "stroke-width": width,
      "stroke-dasharray": pattern});
  }
  function marker(parent, method, x, y, r) {
    const attrs = {stroke: "white", "stroke-width": 1.3, fill: colors[method]};
    if (method === "observed") {
      svgNode(parent, "circle", {cx: x, cy: y, r, ...attrs});
    } else {
      svgNode(parent, "rect", {x: x-r, y: y-r, width: 2*r, height: 2*r, ...attrs,
        transform: method === "hist_mean" ? 'rotate(45 '+x+' '+y+')' : "none"});
    }
  }
  function node(parent, tag, css, text) {
    const el = document.createElement(tag);
    el.style.cssText = css;
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  }
  function button(parent, text, onClick, name) {
    const el = node(parent, "button", "min-height:32px;min-width:34px;padding:4px 10px", text);
    el.type = "button";
    if (name) el.setAttribute("aria-label", name);
    el.addEventListener("click", onClick);
    return el;
  }
  function toggles(parent, choices, initial, changed) {
    const buttons = new Map();
    const select = value => {
      for (const [id, el] of buttons) {
        el.setAttribute("aria-pressed", String(id === value));
        el.style.background = id === value ? ink : "transparent";
        el.style.color = id === value ? "white" : muted;
      }
    };
    for (const [key, text] of choices) {
      buttons.set(key, button(parent, text, () => { select(key); changed(key); }));
    }
    select(initial);
  }
  function frame(root, t) {
    const panel = node(root, "div", "width:100%;min-width:0;font-variant-numeric:tabular-nums");
    panel.className = "tca-forecast-panel";
    const toolbar = node(panel, "div", "display:flex;flex-wrap:wrap;gap:5px;align-items:center");
    const svg = svgNode(panel, "svg", {xmlns: "http://www.w3.org/2000/svg",
      role: "img", width: "100%", "font-family": "system-ui, sans-serif",
      style: "display:block;max-width:100%;height:auto;font-variant-numeric:tabular-nums"});
    const caption = node(panel, "div", "font-size:12px;line-height:1.55;color:"+muted);
    caption.setAttribute("aria-live", "polite");
    const names = {observed: t("实测", "Observed", "Thực đo"),
      persistent: t("持续值", "Persistence", "Duy trì"),
      hist_mean: t("历史均值", "Hist. mean", "TB lịch sử")};
    const width = () => clamp(panel.clientWidth || 600, 280, 950);
    function clear(w, h, name) {
      svg.replaceChildren();
      svg.setAttribute("viewBox", [0, 0, w, h].join(" "));
      svg.setAttribute("aria-label", name);
      svgNode(svg, "title", {}, name);
    }
    function watch(render) {
      let w = width();
      render(w);
      const observer = new ResizeObserver(() => {
        const next = width();
        if (next !== w) { w = next; render(w); }
      });
      observer.observe(panel);
      return () => { observer.disconnect(); panel.remove(); };
    }
    return {panel, toolbar, svg, caption, names, width, clear, watch};
  }

  function trace({root, v, t}) {
    const points = v.datasets.points;
    if (!points?.length) {
      node(root, "p", "", t("无逐点回测数据", "No backtest points", "Không có điểm kiểm thử"));
      return;
    }
    const {panel, toolbar, svg, caption, names, width, clear, watch} = frame(root, t);
    const {slot_min: slot, horizon_min: horizon} = v.scope;
    const total = points.length;
    const unit = t("指数点", "Index points", "Điểm chỉ số");
    const target = t("目标", "Target", "Mục tiêu");
    const absError = t("绝对误差", "Abs. error", "Sai số tuyệt đối");
    // Start at the largest simultaneous overestimate, with no fixed station/date.
    let index = 0, largest = 0;
    points.forEach((p, i) => {
      if (!series.every(key => valid(p[key]))) return;
      const over = Math.min(p.persistent, p.hist_mean) - p.observed;
      if (over > largest) { largest = over; index = i; }
    });
    let span = 6, first, last, x, y, overlay, left, right, top, bottom;
    let pinned = false;
    const size = () => span ? Math.min(total, span * 60 / slot) : total;
    function center() {
      first = clamp(index - Math.floor(size()/2), 0, total-size());
      last = first + size() - 1;
    }
    center();
    toggles(toolbar, [[6, "6 h"], [24, "24 h"], [0, t("全测试段", "All test", "Toàn kỳ")]],
      span, hours => { span = hours; center(); draw(width()); });
    const previous = button(toolbar, "‹", () => choose(index-1, true), t("上一槽","Previous slot","Mốc trước"));
    previous.style.marginLeft = "auto";
    const next = button(toolbar, "›", () => choose(index+1, true), t("下一槽","Next slot","Mốc sau"));
    const slider = node(panel, "input", "display:block;box-sizing:border-box;width:100%;height:30px;margin:0;accent-color:"+ink);
    slider.type = "range";
    slider.min = "0"; slider.max = String(total-1); slider.step = "1";
    slider.setAttribute("aria-label", t("按目标时刻查看", "Inspect target time", "Xem thời điểm đích"));
    slider.addEventListener("input", () => choose(Number(slider.value), true));
    caption.removeAttribute("aria-live");
    svg.style.touchAction = "pan-y";
    function choose(i, pin) {
      pinned = pin;
      index = clamp(i, 0, total-1);
      if (index < first || index > last) { center(); draw(width()); }
      else readout(width());
    }
    function pick(e, click) {
      if (!click && (pinned || e.pointerType !== "mouse")) return;
      const box = svg.getBoundingClientRect();
      const px = (e.clientX-box.left)*svg.viewBox.baseVal.width/box.width;
      const py = (e.clientY-box.top)*svg.viewBox.baseVal.height/box.height;
      if (py < top-6 || py > bottom+8) return;
      const i = clamp(first + Math.round((px-left)/(right-left)*(last-first)), first,last);
      if (click || i !== index) choose(i, click && !(pinned && i === index));
    }
    svg.addEventListener("pointermove", e => pick(e, false));
    svg.addEventListener("click", e => pick(e, true));

    function splitBand(w) {
      const splits = v.datasets.splits;
      const phases = [t("训练","Train","Huấn luyện"), t("验证","Validation","Xác thực"), t("测试","Test","Kiểm thử")];
      const slots = splits.reduce((sum, r) => sum + r.slots, 0);
      let pos = 0;
      splits.forEach((part, i) => {
        const len = w*part.slots/slots;
        const color = ["#687e95","#adbdcc","#007b76"][i];
        const band = svgNode(svg, "rect", {x:pos, y:29, width:Math.max(0,len-2), height:6, rx:2, fill:color});
        svgNode(band,"title",{},phases[i]+" · "+part.start_time.replace("T"," ")+" → "+part.end_time.replace("T"," "));
        label(svg,[1,w/2,w-1][i],21,phases[i]+" "+part.slots,muted,["start","middle","end"][i],w<340?10:11);
        pos += len;
      });
    }
    function draw(w) {
      left = 26; right = w-10; top = 76; bottom = top + clamp(w*0.36,152,240);
      const title = t("历史回测","Historical backtest","Kiểm thử lịch sử")+" · "+horizon+" min · "+unit;
      clear(w,bottom+134,title);
      splitBand(w);
      label(svg,1,57,unit,muted,"start",11);
      label(svg,w-1,57,stamp(points[first].target_time)+" – "+stamp(points[last].target_time),
        ink,"end",w < 340 ? 10 : 11,600);
      x = i => left + (right-left)*(i-first)/Math.max(1,last-first);
      y = value => bottom-(value-1)*(bottom-top)/9;
      for (const tick of [1,4,7,10]) {
        line(svg,left,y(tick),right,y(tick));
        label(svg,left-8,y(tick)+4,tick,muted,"end");
      }
      const ticks = Math.min(last-first,Math.max(2, Math.floor((right-left)/(span ? 77 : 95))));
      for (let j=0; j<=ticks; j++) {
        const i = first+Math.round((last-first)*j/Math.max(ticks,1));
        const time = points[i].target_time;
        label(svg,x(i),bottom+19,span ? time.slice(11) : stamp(time), muted,
          j===0 ? "start" : j===ticks ? "end" : "middle",span?11:10);
      }
      for (const key of [...series].reverse()) {
        let path = "", connected = false;
        for (let i=first; i<=last; i++) {
          const value = points[i][key];
          if (!valid(value)) { connected = false; continue; }
          path += (connected?"L":"M")+x(i).toFixed(2)+" "+y(value).toFixed(2);
          if (!connected && (i===last || !valid(points[i+1][key]))) marker(svg,key,x(i),y(value),2.8);
          connected = true;
        }
        svgNode(svg, "path", {d:path, stroke:colors[key], fill:"none", "stroke-linejoin":"round",
          "stroke-width":key==="observed"?2.2:1.8, "stroke-dasharray":dash[key]});
      }
      overlay = svgNode(svg,"g",{"pointer-events":"none"});
      readout(w);
    }
    function readout(w) {
      const p=points[index];
      previous.disabled = index===0;
      next.disabled = index===total-1;
      slider.value = String(index);
      overlay.replaceChildren();
      line(overlay,x(index),top-3,x(index),bottom+3, muted,1,"3 3");
      const at = bottom+42;
      label(overlay,1,at,target+" "+stamp(p.target_time),ink,"start",w<350?10:12,650);
      label(overlay,w-1,at,"+"+horizon+" min",muted,"end",11,600);
      line(overlay,0,at+10,w,at+10);
      const speech = [p.target_time.replace("T"," ")];
      series.forEach((key,k) => {
        const a = 3 + k*w/3;
        if (valid(p[key])) marker(overlay,key,x(index),y(p[key]),4.6);
        line(overlay,a,at+29,a+19,at+29,colors[key],2,dash[key]);
        marker(overlay,key,a+9,at+29,3.2);
        label(overlay,a+23,at+33,names[key],colors[key],"start",w<340?10:11,600);
        label(overlay,a,at+56,fmt(p[key]),ink,"start",17,650);
        const value = k===0 ? absError : fmt(p[key+"_abs_error"]);
        label(overlay,a,at+76,value,muted,"start",w<360?10:12);
        speech.push(names[key]+" "+fmt(p[key])+(k ? ", "+absError+" "+value : ""));
      });
      const note = [t("持续值取自","Origin","Mốc gốc")+" "+stamp(p.origin_time),
        t("训练同槽","Training matches","Mốc cùng kỳ")+" n="+p.train_n];
      if (!valid(p.observed)) note.push(t("缺实测","No observation","Thiếu thực đo"));
      if (!valid(p.persistent)) note.push(t("缺起报槽","No origin value","Thiếu giá trị gốc"));
      if (!valid(p.hist_mean)) note.push(t("缺同槽样本","No training match","Thiếu mẫu cùng kỳ"));
      caption.textContent = note.join(" · ");
      slider.setAttribute("aria-valuetext",speech.concat(note).join(", "));
    }
    return watch(draw);
  }

  function metrics({root, v, t}) {
    const {toolbar, svg, caption, names, width, clear, watch} = frame(root, t);
    const rows = v.datasets.metrics;
    const horizons = [...new Set(rows.map(r => r.horizon_min))].sort((a,b) => a-b);
    const groups = horizons.map(m => methods.map(key =>
      rows.find(r => r.horizon_min === m && r.method === key)));
    let metric = "mae";
    toggles(toolbar, [["mae","MAE"],["rmse","RMSE"]], metric, key => {
      metric = key;
      draw(width());
    });
    function draw(w) {
      const title = metric.toUpperCase()+" · "+t("指数点，越低越好","Index points · lower is better","Điểm chỉ số · thấp hơn tốt hơn");
      const left=27, right=w-2, top=81, bottom=top+clamp(w*0.33,145,222);
      const step=(right-left)/groups.length;
      const barWidth=Math.min(54,step*0.32);
      const max = Math.max(0,...rows.map(r => r[metric]).filter(valid));
      const tick = [0.01,0.025,0.05,0.1,0.25,0.5,1,2,2.5].find(d => d*4>=max) || 3;
      const y = value => bottom-(bottom-top)*value/(4*tick);
      clear(w,bottom+74,title);
      label(svg,1,21,title,ink,"start",12,600);
      methods.forEach((key,i) => {
        const x=1+i*w/2;
        svgNode(svg,"rect",{x,y:35,rx:i?5:1,width:11,height:11,fill:colors[key]});
        label(svg,x+17,45,names[key],colors[key],"start",12,600);
      });
      for (let k=0;k<=4;k++) {
        const h=y(k*tick);
        line(svg,left,h,right,h,k?grid:muted);
        label(svg,left-5,h+4,Number((k*tick).toFixed(3)),muted,"end",10);
      }
      const results=[];
      const counts=[];
      groups.forEach((pair,j) => {
        const center=left+step*(j+0.5);
        const horizon=horizons[j]+" min";
        const [a,b]=pair;
        const same = a.same_sample && b.same_sample;
        const available = valid(a[metric]) && valid(b[metric]);
        let note;
        if (!available) note=t("不可评估","Unavailable","Không đủ mẫu");
        else if (!same) note=t("样本不同","Different n sets","Khác mẫu");
        else if (a[metric]===b[metric]) note=t("相同","Tie","Bằng nhau");
        else note=names[a[metric]<b[metric]?a.method:b.method];
        label(svg,center,bottom+22,horizon,ink,"middle",12,650);
        label(svg,center,bottom+41,"n="+(same?a.n:a.n+" / "+b.n),muted,"middle",11);
        label(svg,center,bottom+60,note,same&&available?ink:muted,"middle",w<370?10:11,600);
        pair.forEach((r,i) => {
          const x=center+(i?1:-1)*Math.max(step*0.235,21);
          const value=r[metric];
          const h=valid(value)?y(value):bottom;
          const color=colors[r.method];
          const details=names[r.method]+" "+fmt(value,4)+", n="+r.n+"/"+r.possible;
          if (valid(value)) {
            const rect=svgNode(svg,"rect",{x:x-barWidth/2,y:h,width:barWidth,height:bottom-h,
              rx:i?Math.min(7,barWidth/4):1,fill:color});
            svgNode(rect,"title",{},horizon+" · "+details);
          }
          label(svg,x,h-7,fmt(value,4),color,"middle",w<375?10:12,650);
          counts.push(horizon+" "+details);
        });
        results.push(horizon+" "+note);
      });
      svg.setAttribute("aria-label",[title,...counts,...results].join(", "));
      const hint=t("柱下标注误差较小的方法。","The label below each pair names the lower error.",
        "Nhãn dưới mỗi cặp cho biết phương pháp có sai số thấp hơn.");
      const unmatched=groups.filter(([r])=>!r.same_sample);
      caption.textContent=hint+(unmatched.length?" "+t("有效目标不同，共同样本","Different targets. Shared samples",
        "Khác tập đích. Mẫu chung")+" · "+unmatched.map(([r])=>r.horizon_min+" min: "+r.common_n).join(" · "):"");
    }
    return watch(draw);
  }

  window.TCAViz.register("forecast_trace", trace);
  window.TCAViz.register("forecast_metrics", metrics);
})();
