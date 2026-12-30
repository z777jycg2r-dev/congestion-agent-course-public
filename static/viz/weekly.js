// Weekly score views. All interaction is local until a follow-up button is pressed.
(() => {
  "use strict";
  const ink = "#1A293B", muted = "#64748B", red = "#B31526", teal = "#086D70";
  const grid = "#DBE3EB", paper = "#F2F6FA", white = "#FFFFFF";
  const pad = n => String(n).padStart(2, "0");
  const clock = minutes => pad(Math.floor(minutes / 60)) + ":" + pad(minutes % 60);
  const time = hour => clock(hour * 60);
  const fmt = (v, n = 3) => Number.isFinite(v) ? v.toFixed(n) : "—";
  const signed = (v, n = 3) => (v > 0 ? "+" : "") + fmt(v, n);
  const color = v => v > 0 ? red : v < 0 ? teal : muted;
  const clamp = (x, a, b) => Math.max(a, Math.min(x, b));

  function html(parent, name, text, styles) {
    const node = document.createElement(name);
    if (text != null) node.textContent = text;
    if (styles) Object.assign(node.style, styles);
    parent.append(node);
    return node;
  }
  function bar(root) {
    return html(root, "div", null, {
      display: "flex", alignItems: "center", flexWrap: "wrap", gap: "6px", margin: "8px 0"
    });
  }
  function button(parent, name, action) {
    const b = html(parent, "button", name);
    b.type = "button";
    b.addEventListener("click", action);
    return b;
  }
  function pressed(b, yes) {
    b.setAttribute("aria-pressed", String(yes));
    b.style.background = yes ? ink : "";
    b.style.color = yes ? white : "";
  }
  function follow(ctx, parent, which, target) {
    const {ask, t, v} = ctx;
    if (!ask || (v.actions && !v.actions.includes(which))) return;
    const names = {
      profile: t("按小时查看", "Hourly profile", "Xem theo giờ"),
      locate: t("地图定位", "Locate on map", "Xem bản đồ"),
      pairs: t("查看配对与缺测", "Pairs & gaps", "Cặp và ô thiếu")
    };
    button(parent, names[which], () => ask(which, target()));
  }
  function card(root) {
    return html(root, "div", null, {
      background: paper, padding: "10px 12px", borderRadius: "10px", color: ink,
      fontSize: "13px", lineHeight: "1.65", fontVariantNumeric: "tabular-nums",
      overflowWrap: "anywhere"
    });
  }

  // Inline SVG attributes survive serialization by the shared PNG exporter.
  function svg(parent, name, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, val] of Object.entries(attrs)) node.setAttribute(k, val);
    if (text != null) node.textContent = text;
    parent.append(node);
    return node;
  }
  function label(g, x, y, text, anchor = "start", fill = ink, bold = false) {
    return svg(g, "text", {x, y, fill, "text-anchor": anchor, "font-size": 12,
      "font-weight": bold ? 650 : 450}, text);
  }
  function line(g, x1, y1, x2, y2, stroke = grid, width = 1, dash = "") {
    return svg(g, "line", {x1, y1, x2, y2, stroke, "stroke-width": width, "stroke-dasharray": dash});
  }
  function box(g, x, y, width, height, fill, radius = 0) {
    return svg(g, "rect", {x, y, width, height, fill, rx: radius});
  }
  function dot(g, cx, cy, fill, r = 3) {
    return svg(g, "circle", {cx, cy, r, fill, stroke: white, "stroke-width": 1.2});
  }
  function chart(root, name) {
    const g = svg(root, "svg", {
      xmlns: "http://www.w3.org/2000/svg", width: "100%", "font-family": "system-ui, sans-serif", "aria-label": name,
      role: "slider", tabindex: 0, "aria-valuemin": 1, "aria-orientation": "horizontal"
    });
    Object.assign(g.style, {display: "block", height: "auto", cursor: "crosshair",
      userSelect: "none", touchAction: "pan-y", fontVariantNumeric: "tabular-nums"});
    return g;
  }
  function frame(g, w, h, index, count, text) {
    g.replaceChildren();
    g.setAttribute("viewBox", [0, 0, w, h].join(" "));
    g.setAttribute("aria-valuemax", count);
    g.setAttribute("aria-valuenow", index + 1);
    g.setAttribute("aria-valuetext", text);
  }
  function weekdays(t) {
    return t("周一 周二 周三 周四 周五 周六 周日",
      "Mon Tue Wed Thu Fri Sat Sun","T2 T3 T4 T5 T6 T7 CN").split(" ");
  }
  function calendar(g, ctx) {
    const q = ctx.v.scope;
    if (q.weekdays.length === 7) return;
    const names = weekdays(ctx.t);
    const {width, height} = g.viewBox.baseVal;
    g.setAttribute("viewBox", [0, 0, width, height+21].join(" "));
    label(g, 3, height+14, q.weekdays.map(day => names[day]).join(" · "), "start", muted);
  }
  function point(g, event) {
    const m = g.getScreenCTM();
    if (!m) return null;
    return new DOMPoint(event.clientX, event.clientY).matrixTransform(m.inverse());
  }
  function interactive(root, g, state, render, hit, stride = () => 1) {
    let width = 0, hover = null;
    function draw() {
      width = Math.max(264, Math.round(root.getBoundingClientRect().width));
      render(width, hover ?? state.index);
    }
    function select(i) {
      hover = null;
      state.index = clamp(i, 0, state.count - 1);
      draw();
    }
    g.addEventListener("keydown", e => {
      const k = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -stride(), ArrowDown: stride(),
        Home: -state.count, End: state.count}[e.key];
      if (typeof k === "number") {
        e.preventDefault();
        select(state.index + k);
      } else if (e.key === "Escape") {
        hover = null;
        draw();
      }
    });
    g.addEventListener("click", e => {
      const p = point(g, e);
      if (p) {
        const i = hit(p);
        if (i != null) select(i);
      }
    });
    g.addEventListener("pointermove", e => {
      if (e.pointerType !== "mouse" || e.buttons) return;
      const p = point(g, e);
      const next = p ? hit(p) : null;
      if (next !== hover) {
        hover = next;
        draw();
      }
    });
    g.addEventListener("pointerleave", () => {
      if (hover != null) { hover = null; draw(); }
    });
    const observer = new ResizeObserver(() => {
      if (Math.max(264, Math.round(root.getBoundingClientRect().width)) !== width) {
        hover = null;
        draw();
      }
    });
    observer.observe(root);
    draw();
    return {select, cleanup: () => observer.disconnect()};
  }

  function profile(ctx) {
    const {root, t, v} = ctx;
    const {datasets: d, summary: s} = v;
    const rows = d.hourly.slice().sort((a, b) => a.hour - b.hour);
    const peak = s.peak_hour, rise = s.largest_increase_hour;
    const find = h => rows.findIndex(r => r.hour === h);
    const state = {index: Math.max(0, find(rise ?? peak)), count: rows.length};
    const controls = bar(root);
    const high = t("W1 峰值", "W1 peak", "Đỉnh W1");
    const largest = t("最大增幅", "Largest rise", "Tăng mạnh nhất");
    function landmark(name, h) {
      if (h != null) button(controls, name + " " + time(h), () => ui.select(find(h)));
    }
    landmark(peak === rise ? high + " · " + largest : high, peak);
    if (peak !== rise) landmark(largest, rise);
    if (rise == null) html(controls, "span", s.pairs ?
      t("没有上升", "No increase", "Không tăng") : t("无配对", "No pairs", "Không có cặp"));
    const g = chart(root, t("按小时查看配对指数", "Paired scores by hour", "Điểm ghép cặp theo giờ"));
    const detail = card(root);
    const nav = bar(root);
    button(nav, t("上一小时", "Previous hour", "Giờ trước"), () => ui.select(state.index - 1));
    button(nav, t("下一小时", "Next hour", "Giờ sau"), () => ui.select(state.index + 1));
    let zoom = false, start = 0, step;
    const zoomBtn = rows.length > 8 && button(nav, t("放大", "Zoom in", "Phóng to"), () => {
      zoom = !zoom;
      zoomBtn.textContent = zoom ? t("全部小时", "All hours", "Tất cả giờ") : t("放大", "Zoom in", "Phóng to");
      ui.select(state.index);
    });
    const more = html(root, "details");
    const title = html(more, "summary", null, {cursor: "pointer", fontSize: "14px"});
    const days = html(more, "div", null, {fontSize: "13px", fontVariantNumeric: "tabular-nums"});
    follow(ctx, bar(root), "pairs", () => s.sensor);
    const left = 36, top = 38, bottom = 166, baseline = 255, span = 46;
    const maxDelta = Math.max(...rows.map(r => Math.abs(r.delta ?? 0)));
    const bound = Math.ceil(maxDelta * 10) / 10 || 1;
    const y = n => bottom - (n - 1) * (bottom - top) / 9;
    const x = i => left + (i + .5) * step;
    const count = () => zoom ? 8 : rows.length;
    function hit(p) {
      const i = Math.floor((p.x - left) / step);
      return i >= 0 && i < count() && p.y >= top - 8 && p.y <= baseline + span + 18 ? start + i : null;
    }
    function render(w, index) {
      const selected = rows[index], end = w - 14;
      start = zoom ? clamp(state.index - 4, 0, rows.length - 8) : 0;
      const shown = rows.slice(start, start + count());
      step = (end - left) / shown.length;
      const text = time(selected.hour) + "–" + time(selected.hour + 1) +
        " · " + selected.pairs + "/" + selected.expected + t(" 对", " pairs", " cặp");
      const values = "W0 " + fmt(selected.w0) + " → W1 " + fmt(selected.w1) + "   Δ " + signed(selected.delta);
      frame(g, w, 379, index, rows.length, text + " " + values);
      calendar(g, ctx);
      line(g, 0, 332, w, 332);
      label(g, 2, 350, high + " " + (peak == null ? "—" : time(peak)), "start", ink, true);
      label(g, w-2, 350, rise == null ?
        (s.pairs ? t("没有上升", "No increase", "Không tăng") : "—") :
        largest + " " + time(rise), "end", red, true);
      label(g, 2, 370, time(selected.hour) + " · " + selected.pairs + "/" + selected.expected, "start", muted);
      label(g, w-2, 370, "Δ " + signed(selected.delta, 5), "end", ink, true);
      line(g, left, 15, left+22, 15, muted, 2, "5 3");
      label(g, left+27, 19, "W0", "start", muted, true);
      line(g, left+66, 15, left+88, 15, red, 2.4);
      label(g, left+93, 19, "W1", "start", red, true);
      label(g, end, 19, t("配对指数", "Score", "Điểm"), "end", ink, true);
      const cross = x(index - start);
      box(g, cross-step/2, top, step, baseline+span-top, paper, 3);
      for (const tick of [1, 4, 7, 10]) {
        line(g, left, y(tick), end, y(tick));
        label(g, left-8, y(tick)+4, tick, "end", muted);
      }
      for (const [field, stroke] of [["w0", muted], ["w1", red]]) {
        let path = "", connected = false;
        shown.forEach((r, i) => {
          if (r[field] == null) { connected = false; return; }
          path += (connected ? " L" : " M") + x(i) + " " + y(r[field]);
          connected = true;
        });
        svg(g, "path", {d: path, fill: "none", stroke, "stroke-width": 2.2,
          "stroke-linejoin": "round", "stroke-dasharray": field === "w0" ? "5 4" : "none"});
        shown.forEach((r, i) => {
          if (r[field] != null) dot(g, x(i), y(r[field]), stroke, start+i === index ? 4.8 : 2.5);
        });
      }
      label(g, left, 196, "Δ = W1 − W0", "start", ink, true);
      label(g, end, 196, t("+ 恶化   − 缓解", "+ Worse   − Better", "+ Xấu đi   − Tốt hơn"), "end", ink, true);
      for (const tick of [-1, 0, 1]) {
        const yy = baseline - tick * span;
        line(g, left, yy, end, yy, tick ? grid : muted);
        label(g, left - 6, yy+4, tick ? fmt(bound*tick,1) : "0", "end", muted);
      }
      const every = Math.ceil(30 / step);
      shown.forEach((r, i) => {
        const xx = x(i), h = r.delta * span / bound;
        if (r.delta == null) label(g, xx, baseline + 4, "×", "middle", muted);
        else {
          const bw = Math.min(step*.68, 38);
          box(g, xx-bw/2, baseline-Math.max(0,h), bw, Math.max(1,Math.abs(h)), color(r.delta), 1.5);
        }
        if (!(i % every)) label(g, xx, 321, pad(r.hour), "middle", muted);
        if (r.hour === peak) svg(g, "circle", {cx: xx, cy: y(r.w1), r: 6, fill: "none", stroke: red});
        if (r.hour === rise) dot(g, xx, baseline-h, red, 4);
      });
      line(g, cross, top, cross, bottom, ink, 1, "2 3");
      line(g, cross, baseline-span, cross, baseline+span, ink, 1, "2 3");
      detail.replaceChildren();
      html(detail, "strong", text);
      html(detail, "div", values);
      const speed = d.speed_hourly?.find(r => r.hour === selected.hour);
      if (speed) {
        const drop = speed.drop_pct == null ? "" :
          " · " + t("降幅 ", "Drop ", "Mức giảm ") + signed(speed.drop_pct,1) + "%";
        html(detail, "div", t("独立五分钟均速", "Separate 5-min readings", "Mẫu 5 phút riêng") +
          " · mph" + drop, {color: muted});
        html(detail, "div", fmt(speed.speed0,2) + " (" + speed.n0 + "/" + speed.expected +
          ") → " + fmt(speed.speed1,2) + " (" + speed.n1 + "/" + speed.expected + ")");
      }
      title.textContent = time(selected.hour) + " · " + t("查看日期对", "Date pairs", "Các cặp ngày");
      days.replaceChildren();
      for (const row of d.daily.filter(r => r.hour === selected.hour)) {
        const item = html(days, "div", null, {padding: "6px 0", borderBottom: "1px solid "+grid});
        html(item, "strong", row.date0 + " → " + row.date1 + " · " + row.pairs + "/" + row.expected);
        html(item, "div", "W0 " + fmt(row.w0) + " → W1 " + fmt(row.w1) + " · Δ " + signed(row.delta));
        const raw = d.speed_daily?.find(r => r.hour === row.hour && r.date1 === row.date1);
        if (raw) html(item, "div", fmt(raw.speed0,2) + " (" + raw.n0 + "/" + raw.expected +
          ") → " + fmt(raw.speed1,2) + " (" + raw.n1 + "/" + raw.expected + ") mph", {color: muted});
      }
    }
    const ui = interactive(root, g, state, render, hit);
    return ui.cleanup;
  }

  window.TCAViz.register("weekly_profile", profile);

  function rank(ctx) {
    const {root, v, t} = ctx;
    const q = v.scope;
    const controls = bar(root);
    const names = {
      w0: t("W0 指数", "W0 score", "Điểm W0"),
      w1: t("W1 指数", "W1 score", "Điểm W1"),
      delta: t("配对增幅", "Paired change", "Chênh lệch cặp")
    };
    const state = {count: v.datasets.ranking.length, index: 0};
    let metric = q.metric, rows = v.datasets.ranking;
    const buttons = new Map();
    for (const key of (metric === "w0" ? ["w0","w1","delta"] : ["w1","delta"])) {
      buttons.set(key, button(controls, names[key], () => {
        const sid = rows[state.index].sensor;
        metric = key;
        const sign = q.order === "asc" ? 1 : -1;
        rows = key === q.metric ? v.datasets.ranking : v.datasets.ranking.slice().sort((a,b) =>
          Number(valid(b)) - Number(valid(a)) ||
          (valid(a) ? sign * (a[key]-b[key]) : 0) || a.sensor.localeCompare(b.sensor));
        ui.select(rows.findIndex(r => r.sensor === sid));
      }));
    }
    function valid(r) {
      if (metric === q.metric) return r.eligible;
      return metric === "delta" ? r.delta_eligible : r[metric] != null &&
        (!q.complete_pairs || r.pairs === r.possible);
    }
    const g = chart(root, t("选择测点", "Select sensor", "Chọn trạm"));
    g.setAttribute("aria-orientation", "vertical");
    const detail = card(root);
    const actions = bar(root);
    for (const action of ["profile","locate","pairs"]) follow(ctx, actions, action, () => rows[state.index].sensor);
    const start = 48, step = 31, end = start + state.count*step;
    function render(w, index) {
      for (const [key, btn] of buttons) pressed(btn, key === metric);
      const row = rows[index], change = metric === "delta";
      const coverage = row.pairs + "/" + row.possible;
      const selected = row.sensor + " · " + names[metric] + " " + (change ? signed(row.delta,4) : fmt(row[metric]));
      frame(g,w,end+28,index,state.count,selected + " · " + coverage);
      calendar(g, ctx);
      const vals = rows.filter(valid).map(r => r[metric]);
      const lo = Math.min(0,...vals), hi = Math.max(0,...vals);
      const a = 78, b = w-65;
      const x = n => a + (b-a) * (n-lo) / (hi-lo || 1);
      const zero = x(0);
      label(g, 4, 15, names[metric] + (change ? " · W1 − W0" : ""), "start", ink, true);
      label(g, w-4, 15, vals.length + "/" + rows.length + t(" 入选"," eligible"," đạt"), "end", muted);
      label(g, 4, 36, t("测点", "Sensor", "Trạm"), "start", muted);
      label(g, w-4, 36, change ? "Δ" : metric.toUpperCase(), "end", muted);
      const ticks = [0];
      for (const value of [lo, hi]) if (Math.abs(x(value) - zero) > 30) ticks.push(value);
      for (const value of ticks) {
        label(g, x(value), 36, value ? fmt(value,2) : "0", "middle", muted);
        line(g,x(value),start,x(value),end,value ? grid : muted);
      }
      rows.forEach((r,i) => {
        const cy = start + (i+.5)*step;
        const active = index === i, ok = valid(r), value = r[metric];
        const fill = !ok ? muted : change ? color(value) : ink;
        if (active) {
          box(g, 0, cy-14, w, 28, paper, 5).setAttribute("fill-opacity",".85");
          box(g, 0, cy-11, 3, 22, ink, 2);
        }
        label(g, 7, cy+4, ok ? i+1 : "–", "start", muted);
        label(g, 71, cy+4, r.sensor, "end", ok ? ink : muted, active);
        if (ok) {
          const xx = x(value);
          box(g, Math.min(xx,zero), cy-6, Math.max(1,Math.abs(xx-zero)), 12, fill, 2);
        }
        label(g, w-4, cy+4, ok ? (change ? signed(value) : fmt(value)) : "—", "end", fill, active);
      });
      label(g,4,end+18,change ?
        t("+ 恶化   − 缓解", "+ Worse   − Better", "+ Xấu đi   − Cải thiện") :
        t("非配对周均值","Single-week mean","Trung bình tuần"),"start",ink);
      label(g,w-4,end+18,change ? "≥ " + fmt(q.min_coverage*100,0) + "%" : "1 – 10", "end", muted);
      detail.replaceChildren();
      html(detail, "strong", selected);
      html(detail, "div", t("有效配对 ","Matched pairs ","Cặp hợp lệ ") + coverage +
        (valid(row) ? "" : " · " + t("未入选", "Excluded", "Không đủ điều kiện")));
      html(detail, "div", t("配对均值 ", "Paired means ", "Điểm ghép ") +
        "W0 " + fmt(row.paired_w0,5) + " → W1 " + fmt(row.paired_w1,5));
      html(detail, "div", t("单周均值 ", "Week means ", "Điểm tuần ") +
        "W0 " + fmt(row.w0,5) + " · W1 " + fmt(row.w1,5));
      if (row.missing.length) {
        const list = html(detail, "details");
        html(list, "summary", t("缺测槽 ", "Missing slots ", "Ô thiếu ") + row.missing.length, {cursor:"pointer"});
        html(list, "div", row.missing.join(" · "));
      }
    }
    const ui = interactive(root, g, state, render, p =>
      p.y >= start && p.y < end ? Math.floor((p.y-start)/step) : null);
    return ui.cleanup;
  }
  window.TCAViz.register("weekly_rank", rank);

  function pairs(ctx) {
    const {root,t,v} = ctx;
    const {slots,curve} = v.datasets, s = v.summary;
    const dayNames = weekdays(t);
    const days = [...new Set(slots.map(r => r.date1))];
    const perDay = slots.length / days.length;
    const minutes = v.scope.slot_min;
    const missing = slots.map((r,i) => r.delta == null ? i : -1).filter(i => i >= 0);
    const state = {index: missing[0] ?? 0, count: slots.length};
    const controls = bar(root);
    const select = html(controls,"select",null,{font:"inherit",padding:"5px 7px",border:"1px solid "+grid,
      color:ink,background:white,borderRadius:"7px",maxWidth:"100%"});
    select.setAttribute("aria-label",t("选择日期","Choose date","Chọn ngày"));
    days.forEach((date,i) => {
      const r = slots[i*perDay];
      html(select, "option", dayNames[r.weekday] + " · " + date).value = i;
    });
    select.addEventListener("change", () => ui.select(Number(select.value)*perDay + state.index%perDay));
    if (missing.length) button(controls,t("定位缺测","Find gap","Tìm ô thiếu") + " (" + missing.length + ")",
      () => ui.select(missing.find(i => i > state.index) ?? missing[0]));
    const g = chart(root,t("逐槽指数变化","Score changes by slot","Thay đổi điểm theo ô"));
    const detail = card(root);
    const nav = bar(root);
    button(nav,t("上一格","Previous slot","Ô trước"),() => ui.select(state.index-1));
    button(nav,t("下一格","Next slot","Ô sau"),() => ui.select(state.index+1));
    if (curve.length) {
      html(root,"div",t("速度标尺","Calibration","Hiệu chỉnh") + " · " + fmt(s.v_jam,5) +
        " – " + fmt(s.v_free,5) + " mph · n = " + (s.valid_readings ?? "—"),
        {fontSize:"12px",color:muted,lineHeight:"1.6"});
    }
    const magnitude = Math.max(...slots.map(r => Math.abs(r.delta ?? 0))) || 1;
    const x0 = 43, top = 49, rh = 25;
    let cols, lines, cw, first, length, compact;
    function hit(p) {
      const i = Math.floor((p.x-x0)/cw), j = Math.floor((p.y-top)/rh);
      const offset = j*cols+i;
      if (i < 0 || i >= cols || j < 0 || j >= lines || offset >= length) return null;
      return first + offset;
    }
    function paint(x,y,w,h,delta) {
      if (delta == null) {
        box(g,x,y,w,h,grid);
        for (let k = 3; k < h+w; k+=6) {
          line(g, x+Math.max(0,k-h), y+Math.min(h,k), x+Math.min(w,k), y+Math.max(0,k-w), muted);
        }
      } else {
        box(g,x,y,w,h,"#EDF1F4");
        if (delta) box(g,x,y,w,h,color(delta)).setAttribute("fill-opacity", Math.sqrt(Math.abs(delta)/magnitude));
      }
    }
    function readings(r, side) {
      const raw = r["raw"+side], score = r["w"+side];
      const title = "W"+side+" · "+r["date"+side];
      const part = html(detail,"div",null,{marginTop:"6px"});
      html(part,"strong",title+" · "+(score == null ? t("无读数","No reading","Thiếu dữ liệu") : fmt(score)));
      if (!raw) return null;
      const valid = raw.filter(Number.isFinite);
      html(part,"div",raw.map(x=>fmt(x)).join(" · ")+" mph");
      const mean = valid.length ? valid.reduce((a,b)=>a+b,0)/valid.length : null;
      html(part,"div",valid.length+"/"+raw.length+" × "+s.raw_step_min+" min · " +
        t("均速 ","Mean ","Trung bình ")+fmt(mean,2)+" mph → "+fmt(score),{color:muted});
      return mean;
    }
    function render(w,index) {
      const r = slots[index], day = Math.floor(state.index/perDay);
      compact = w < 560;
      select.value = String(day);
      first = compact ? day*perDay : 0;
      length = compact ? perDay : slots.length;
      cols = compact ? Math.min(perDay,Math.floor(360/minutes)) : perDay;
      lines = Math.ceil(length/cols);
      cw = (w-x0-7)/cols;
      const bottom = top+rh*lines;
      const title = clock(r.slot*minutes)+"–"+clock((r.slot+1)*minutes)+" · Δ "+signed(r.delta);
      const footer = bottom + (curve.length ? 198 : 61);
      frame(g,w,footer+27,index,state.count,r.date0+" → "+r.date1+" · "+title);
      calendar(g, ctx);
      label(g,3,footer,r.date0+" → "+r.date1,"start",ink,true);
      label(g,3,footer+18,title,"start",ink,true);
      label(g,3,16,"Δ = W1 − W0","start",ink,true);
      label(g,w-4,16,s.pairs+"/"+s.expected+t(" 对"," pairs"," cặp"),"end",ink,true);
      const every = compact ? Math.ceil(43/cw) : Math.max(1,Math.ceil(43/cw/(60/minutes)))*(60/minutes);
      for (let i=0; i<cols; i+=every) {
        const text = compact ? (i ? "+"+(i*minutes)+"m" : "min") : clock(slots[i].slot*minutes);
        label(g,x0+i*cw,39,text,"start",muted);
        if ((cols-i-every)*cw < 38) break;
      }
      for (let j=0; j<lines; j++) {
        const item = slots[first+j*cols];
        label(g, x0-6, top+j*rh+16, compact ? clock(item.slot*minutes) : dayNames[item.weekday], "end", muted);
      }
      for (let i=0; i<length; i++) {
        const x = x0+(i%cols)*cw, y = top+Math.floor(i/cols)*rh;
        paint(x,y,cw-.5,rh-1,slots[first+i].delta);
      }
      const offset = index-first;
      const sx = x0+(offset%cols)*cw, sy = top+Math.floor(offset/cols)*rh;
      for (const [stroke,sw] of [[white,4],[ink,2]]) {
        svg(g,"rect",{x:sx-.5,y:sy-.5,width:cw+.5,height:rh,stroke,fill:"none","stroke-width":sw,rx:1});
      }
      const mid = bottom+18;
      label(g,3,mid+4,"−"+fmt(magnitude,2),"start",teal,true);
      for (let j=-4;j<=4;j++) paint(49+(j+4)*10,mid-6,10,12,j*magnitude/4);
      label(g,145,mid+4,"+"+fmt(magnitude,2),"start",red,true);
      paint(w-70,mid-6,12,12,null);
      label(g,w-2,mid+4,t("缺测","Missing","Thiếu"),"end",muted);
      label(g,94,mid+19,"0","middle",muted);
      label(g,w-2,mid+19,t("+ 恶化", "+ Worse", "+ Xấu đi"),"end",red);
      detail.replaceChildren();
      html(detail,"strong",title);
      const speeds = [readings(r,0),readings(r,1)];
      if (!curve.length) return;
      const y = score => bottom+146-(score-1)*8;
      const x = speed => 26+(w-42)*speed/curve[curve.length-1].speed;
      label(g,3,bottom+60,t("均速 → 指数","Speed → score","Tốc độ → điểm"),"start",ink,true);
      label(g,w-70,bottom+60,"● W0","start",muted,true);
      label(g,w-34,bottom+60,"● W1","start",red,true);
      for (const score of [1,5,10]) {
        label(g,18,y(score)+4,score,"end",muted);
        line(g,26,y(score),w-16,y(score));
      }
      for (const v of [0,s.v_jam,s.v_free]) {
        line(g,x(v),y(1),x(v),y(10),grid,1,"3 3");
        label(g,x(v),bottom+163,v ? fmt(v,2) : "0","middle",muted);
      }
      label(g,w-5,bottom+180,"mph","end",muted);
      svg(g,"polyline",{points:curve.map(p=>x(p.speed)+","+y(p.score)).join(" "),stroke:ink,
        "stroke-width":2.1,fill:"none"});
      speeds.forEach((speed,i) => {
        if (speed != null && r["w"+i] != null) dot(g,x(speed),y(r["w"+i]),i ? red : muted,i ? 4 : 5);
      });
    }
    const ui = interactive(root,g,state,render,hit,()=>perDay);
    return ui.cleanup;
  }
  window.TCAViz.register("score_pairs", pairs);
})();
