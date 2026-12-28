// Projections only. Selecting an hour, cell or comparison row is local.
(() => {
  "use strict";
  const ink = "#1a293b", muted = "#52667b", line = "#d9e3ea", red = "#b31526",
    teal = "#086d70", blue = "#245b87", pale = "#f1f6fa", white = "#fff";
  const num = (x, n = 2) => Number.isFinite(x) ? x.toFixed(n) : "—";
  const signed = x => (x > 0 ? "+" : "") + num(x);
  const pct = x => num(100 * x, 1) + "%";
  const pair = d => d.pairs + "/" + d.expected_pairs;
  const pad = h => String(h).padStart(2, "0");
  const period = (h, end = h + 1) => pad(h) + ":00–" + pad(end) + ":00";
  const date = d => d.slice(5).replace("-", "/");
  const dates = r => date(r.previous_date) + " → " + date(r.current_date);
  let instance = 0;

  function node(parent, tag, text, css = "") {
    const e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (css) e.style.cssText = css;
    parent.append(e);
    return e;
  }
  function draw(parent, tag, attr, text) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attr)) e.setAttribute(key, value);
    if (text != null) e.textContent = text;
    parent.append(e);
    return e;
  }
  function label(g, x, y, text, color = muted, anchor = "start", size = 11, weight = 500) {
    return draw(g, "text", {x, y, fill: color, "font-weight": weight,
      "text-anchor": anchor, "font-size": size}, text);
  }
  function rect(g, x, y, width, height, fill, rx = 0, more = {}) {
    return draw(g, "rect", {x, y, width, height, fill, rx, ...more});
  }
  function rule(g, x1, y1, x2, y2, stroke = line, sw = 1) {
    return draw(g, "line", {x1, y1, x2, y2, stroke, "stroke-width": sw});
  }
  function canvas(parent, width, height, aria) {
    const svg = draw(parent, "svg", {width, height, viewBox: [0, 0, width, height].join(" "),
      role: "img", "aria-label": aria, "font-family": "system-ui, sans-serif",
      style: "display:block;width:100%;height:auto;font-variant-numeric:tabular-nums"});
    rect(svg, 0, 0, width, height, white);
    return svg;
  }
  function bar(parent) {
    return node(parent, "div", null, "display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin:8px 0");
  }
  function choice(parent, title, options, initial, changed) {
    const select = node(parent, "select", null,
      "font:inherit;font-size:13px;border:1px solid #c7d5df;border-radius:7px;background:white;color:#1a293b;min-height:36px;max-width:100%;padding:3px 5px");
    select.setAttribute("aria-label", title);
    options.forEach((name, i) => { node(select, "option", name).value = i; });
    select.selectedIndex = initial;
    select.addEventListener("change", () => changed(select.selectedIndex));
    return select;
  }
  function panel(root) {
    const p = node(root, "div", null,
      "font-size:13px;line-height:1.65;padding:9px 12px;color:#1a293b;background:#f1f6fa;border-radius:9px;overflow-wrap:anywhere");
    p.setAttribute("aria-live", "polite");
    return p;
  }
  function responsive(parent, render) {
    let width = 0;
    function refresh() {
      const next = Math.max(292, Math.floor(parent.clientWidth || 580));
      if (next !== width) {
        width = next;
        parent.replaceChildren();
        render(next);
      }
    }
    refresh();
    if (typeof ResizeObserver !== "undefined") {
      const obs = new ResizeObserver(refresh);
      obs.observe(parent);
      return () => obs.disconnect();
    }
    window.addEventListener("resize", refresh);
    return () => window.removeEventListener("resize", refresh);
  }

  function matrix({root, v, t}) {
    const {cells, hourly, daily, stations} = v.datasets;
    const s = v.summary, scope = v.scope, cols = hourly.length;
    if (!cols || !daily.length || cells.length !== cols * daily.length) return;
    const missing = t("无配对","No pair","Thiếu cặp");
    const coverage = t("覆盖率","Coverage","Độ phủ");
    const loss = t("降速","Speed loss","Giảm tốc");
    const threshold = num(scope.coverage_threshold * 100, 0) + "%";
    const below = t("小时覆盖不足","Low hourly coverage","Giờ thiếu mẫu");
    const reason = {
      no_pair: t("所选范围没有可比配对。","No pairs in this window.","Không có cặp trong khoảng này."),
      insufficient_coverage: t("路组覆盖不足，无法指定降速峰时。","Road coverage too low to select a peak.","Độ phủ của nhóm không đủ để chọn giờ đỉnh."),
      no_eligible_decline: t("达标小时均未降速。","No eligible hour slowed.","Không giờ đủ mẫu nào giảm tốc.")
    };
    const controls = bar(root);
    const host = node(root,"div");
    const readout = panel(root);
    let byCount = v.kind === "road_coverage", col = Math.max(0, hourly.findIndex(h => h.hour === s.peak_hour));
    let row = 0, redraw, mark;
    const dateSelect = choice(controls, t("日期对","Paired dates","Cặp ngày"), daily.map(dates), row, i => select(i, col));
    const hourSelect = choice(controls, t("时段","Hour","Giờ"), hourly.map(h => period(h.hour)), col, j => select(row, j));
    choice(controls,t("指标","Metric","Chỉ số"),[loss + " · mph",coverage],+byCount, i => {
      byCount = !!i;
      redraw();
    });
    const hatch = "tca-road-hatch-" + (++instance);
    function select(i, j) {
      row = Math.max(0, Math.min(daily.length - 1, i));
      col = Math.max(0, Math.min(cols - 1, j));
      dateSelect.selectedIndex = row;
      hourSelect.selectedIndex = col;
      mark();
      const k = row * cols + col, cell = cells[k], h = hourly[col];
      readout.replaceChildren();
      const speeds = d => num(d.previous) + " → " + num(d.current) + " mph";
      const detail = d => pair(d) + " · " + pct(d.coverage) + " · " +
        (d.pairs ? speeds(d) + " (" + signed(d.drop) + ")" : missing);
      if (s.peak_reason) node(readout, "div", reason[s.peak_reason], "font-weight:600");
      node(readout, "strong", dates(cell) + "  ·  " + period(h.hour));
      node(readout, "div", detail(cell));
      node(readout, "div", t("两周各自达标站数","Qualified sites by week","Số trạm đạt theo tuần") +
        "  " + cell.previous_qualified + " → " + cell.current_qualified + " / " + s.mapped_sites);
      if (stations && stations[k]) {
        const a = stations[k], n = scope.expected_samples_per_hour;
        node(readout,"div", t("测点","Sensor","Trạm") + " " + a.sensor + " · " +
          num(a.previous,4) + " (" + a.previous_count + "/" + n + ") → " +
          num(a.current,4) + " (" + a.current_count + "/" + n + ") mph · " +
          (a.eligible ? signed(a.drop) + " mph" : missing), "border-top:1px solid #d9e3ea;margin-top:5px;padding-top:5px");
      }
      node(readout, "div", t("整列","Whole column","Cả cột") + " · " + detail(h),
        "font-weight:600;border-top:1px solid #d9e3ea;margin-top:5px;padding-top:5px");
      node(readout, "div", (h.days_total ? t("变慢日 / 可比日","Slower / paired days","Ngày chậm / có cặp") +
        "  " + h.days_down + "/" + h.days_total : missing) + (h.eligible ? "" : " · " + below + " < " + threshold));
    }
    return responsive(host, w => {
      redraw = () => {
        host.replaceChildren();
        const x = 45, top = 85, step = (w - x - 6) / cols, dy = 26;
        const bottom = top + daily.length * dy, base = bottom + 74;
        const svg = canvas(host, w, bottom + 158, scope.entity_id + " · " + (byCount ? coverage : loss));
        const pattern = draw(draw(svg, "defs", {}), "pattern", {id:hatch, width:6, height:6, patternUnits:"userSpaceOnUse"});
        rect(pattern,0,0,6,6,"#eef2f6");
        rule(pattern,0,6,6,0,"#a0afbc");
        const empty = "url(#" + hatch + ")";
        const maxCell = Math.max(0, ...cells.map(r => Math.abs(r.drop))) || 1;
        const maxBar = byCount ? 1 : Math.max(0, ...hourly.map(h => Math.abs(h.drop))) || 1;
        const legend = byCount ? [[blue,coverage+" 0–100%"]] :
          [[red,t("+ 变慢","+ Slower","+ Chậm")],[teal,t("− 变快","− Faster","− Nhanh")]];
        legend.push([empty,missing]);
        label(svg, 4, 17, scope.entity_id, ink, "start", 13, 700);
        label(svg,w-5,17,pair(s)+" · "+pct(s.coverage),ink,"end",11,600);
        let lx = 5;
        for (const [color, title] of legend) {
          rect(svg,lx,31,11,11,color,2);
          label(svg,lx+15,41,title,ink);
          lx += byCount ? 134 : 87;
        }
        label(svg,4,61,byCount ? coverage : loss + " · mph",muted);
        const current = label(svg,w-5,61,"",ink,"end",11,700);
        const stride = Math.max(1, Math.ceil(25 / step));
        const centers = j => x + step * (j + .5);
        hourly.forEach((h,j) => {
          if (j % stride === 0 || cols <= 2) label(svg,centers(j),top-6,pad(h.hour),ink,"middle");
        });
        daily.forEach((d,i) => {
          const y = top + i * dy;
          label(svg,x-5,y+17,date(d.current_date),muted,"end",10);
          hourly.forEach((h,j) => {
            const c = cells[i*cols+j];
            const intensity = byCount ? c.coverage : Math.sqrt(Math.abs(c.drop)/maxCell);
            const color = byCount ? blue : c.drop > 0 ? red : c.drop < 0 ? teal : "#b9c6d1";
            const area = draw(svg,"g",{cursor:"pointer"});
            rect(area,x+step*j,y,step-1,dy-2,c.pairs ? color : empty,2,
              {"fill-opacity":c.pairs ? .10+.9*intensity : 1});
            if (c.pairs && (!byCount || step >= 27)) {
              const text = byCount ? (step >= 42 ? num(c.coverage*100,0)+"%" : c.pairs) :
                step >= 43 ? signed(c.drop) : c.drop > 0 ? "+" : c.drop < 0 ? "−" : "0";
              label(area,centers(j)-.5,y+16,text,intensity > .58 ? white : ink,"middle",step < 15 ? 9 : 10,600);
            }
            draw(area,"title",{},dates(c)+" · "+period(h.hour)+" · "+pair(c)+" · "+
              (c.pairs ? (byCount ? pct(c.coverage) : signed(c.drop)+" mph") : missing));
            area.addEventListener("click", () => select(i,j));
          });
        });
        const zero = byCount ? base+39 : base;
        rule(svg,x,zero,w-6,zero,"#8193a2");
        label(svg,x-6,zero+3,"0",muted,"end",10);
        label(svg,x-6,base-36,byCount ? "100%" : num(maxBar),muted,"end",10);
        if (!byCount) label(svg,x-6,base+43,"−"+num(maxBar),muted,"end",10);
        hourly.forEach((h,j) => {
          const cx = centers(j), bw = Math.min(step*.69,40);
          const height = byCount ? 78*h.coverage : (h.drop || 0)/maxBar * 39;
          if (!h.eligible) rect(svg,cx-step/2,base-42,step-1,84,"#e7ecf1",1);
          if (!h.pairs) rect(svg,cx-bw/2,zero-8,bw,8,empty);
          else rect(svg,cx-bw/2,zero-Math.max(height,0),bw,Math.abs(height),
            !h.eligible ? "#8597a9" : byCount ? blue : h.drop > 0 ? red : teal,1.5);
          if (j%stride === 0) label(svg,cx,base+56,pad(h.hour),ink,"middle");
          rect(svg,cx-step/2,base-43,step,100,"transparent",0,{cursor:"pointer"})
            .addEventListener("click",()=>select(row,j));
        });
        if (byCount) {
          const y = zero - 78*scope.coverage_threshold;
          rule(svg,x,y,w-6,y,ink).setAttribute("stroke-dasharray","4 3");
          label(svg,x-6,y+3,threshold,muted,"end",10);
        }
        rect(svg,4,base+71,11,10,"#8597a9",2);
        label(svg,20,base+80,below+" < "+threshold);
        const column = rect(svg,0,top-2,step+1,bottom-top+119,"none",3,
          {stroke:ink,"stroke-width":1.4,"pointer-events":"none"});
        const focus = draw(svg,"g",{"pointer-events":"none"});
        rect(focus,0,0,step-1,dy-2,"none",2,{stroke:white,"stroke-width":4});
        rect(focus,0,0,step-1,dy-2,"none",2,{stroke:ink,"stroke-width":2});
        mark = () => {
          const h = hourly[col];
          current.textContent = period(h.hour)+" · "+(h.pairs ? (byCount ? pct(h.coverage) : signed(h.drop)+" mph") : missing);
          column.setAttribute("x",x+step*col-1);
          focus.setAttribute("transform","translate("+(x+step*col)+" "+(top+row*dy)+")");
        };
        svg.setAttribute("tabindex","0");
        svg.addEventListener("keydown",e => {
          const keys = {ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]};
          if (!Object.hasOwn(keys,e.key)) return;
          e.preventDefault();
          const [di,dj]=keys[e.key];
          select(row+di,col+dj);
        });
        select(row,col);
      };
      redraw();
    });
  }

  // Prefer sentence boundaries, then words. Keep source statements intact.
  function wrap(text, width, size) {
    const ctx = document.createElement("canvas").getContext("2d");
    ctx.font = "500 " + size + "px system-ui, sans-serif";
    const lines = [];
    for (const sentence of text.split(/(?<=[。；！？]|[.;!?](?=\s))/u)) {
      let part = "";
      for (const word of sentence.match(/[\p{Script=Han}]|[\p{L}\p{M}\d]+|./gu) || []) {
        if (part && ctx.measureText(part+word).width > width && !/^[。，、；：,.!?;]$/.test(word)) {
          lines.push(part.trim());
          part = "";
        }
        part += part ? word : word.trimStart();
      }
      if (part.trim()) lines.push(part.trim());
    }
    return lines;
  }

  function advice({root, v, t}) {
    const s = v.summary, data = v.datasets;
    const evidence = {
      "分时流量":t("分时流量","Hourly volumes","Lưu lượng theo giờ"),
      "出行需求":t("出行需求","Travel demand","Nhu cầu đi lại"),
      "替代通道剩余容量":t("替代通道剩余容量","Spare capacity on alternate routes","Công suất còn lại của tuyến thay thế"),
      "限行信息":t("限行信息","Access restrictions","Hạn chế lưu thông"),
      "匝道流量":t("匝道流量","Ramp volume","Lưu lượng trên nhánh"),
      "匝道排队":t("匝道排队","Ramp queues","Hàng chờ trên nhánh"),
      "事件记录":t("事件记录","Incident logs","Nhật ký sự cố"),
      "占用车道数":t("占用车道数","Blocked lanes","Số làn bị chiếm"),
      "预计清障时间":t("预计清障时间","Estimated clearance time","Thời gian dự kiến giải tỏa"),
      "施工计划":t("施工计划","Work schedule","Kế hoạch thi công"),
      "占道许可":t("占道许可","Lane occupation permit","Giấy phép chiếm làn"),
      "工期":t("工期","Duration of work","Thời gian thi công")
    };
    const patterns = {
      repeated:t("反复变慢","Repeated slowdown","Giảm tốc lặp lại"),
      isolated:t("单日变慢","One slower day","Chậm hơn một ngày"),
      unresolved:t("规律未明","Pattern unresolved","Chưa rõ quy luật")
    };
    const observation = s.basis === "scenario" ? t("假设情境","Hypothetical scenario","Tình huống giả định") :
      (v.scope.hour == null ? "" : period(v.scope.hour)+" · ") +
      t("变慢日","Slower days","Ngày chậm")+" "+s.days_down+"/"+s.days_total;
    const note = t("待核实的建议，不能据此认定成因或执行管控。",
      "Candidates only. Neither cause nor intervention is confirmed.",
      "Chỉ là đề xuất, chưa xác nhận nguyên nhân hay biện pháp.");
    const host = node(root,"div");
    return responsive(host,w => {
      const svg = canvas(host,w,100,observation);
      let y = 20;
      const paragraph = (x, text, color, size, weight) => {
        for (const chunk of wrap(text,w-x-22,size)) {
          label(svg,x,y,chunk,color,"start",size,weight);
          y += size+6;
        }
      };
      paragraph(8,(v.scope.entity_type === "road" ? v.scope.entity_id+" · " : "")+patterns[s.pattern],ink,14,650);
      paragraph(8,observation,blue,12,600);
      paragraph(8,note,muted,11,500);
      if (!data.paths.length) paragraph(8,t("没有可核实的知识路径","Insufficient evidence","Chưa đủ bằng chứng"),red,12,600);
      const start = y-6;
      for (const path of data.paths) {
        const opt = data.options.find(o => "measure:"+o.id === path.measure);
        const card = data.citations.find(c => "card:"+c.id === path.card);
        if (!opt || !card || opt.actionable !== false || opt.card !== card.id) continue;
        const inputs = data.requirements.filter(r=>r.id===opt.id).map(r=>evidence[r.missing] || r.missing);
        const top = y;
        rule(svg,11,start,11,top+18,"#97acbd",1.5);
        rule(svg,11,top+18,26,top+18,"#97acbd",1.5);
        draw(svg,"circle",{cx:11,cy:top+18,r:4,fill:teal,stroke:white});
        const bg = rect(svg,24,top,w-27,1,pale,9);
        y += 22;
        paragraph(36,t("候选措施","Candidate","Đề xuất")+" · "+opt.id,blue,12,650);
        paragraph(36,opt.text,ink,13,500);
        y += 2;
        paragraph(36,t("先核实","Verify first","Cần xác minh")+" · "+inputs.join(" / "),teal,12,550);
        rule(svg,36,y-3,w-16,y-3);
        y+=13;
        paragraph(36,card.id+" · "+card.title,ink,11,600);
        paragraph(36,card.source,muted,11,500);
        bg.setAttribute("height",y-top+2);
        y+=13;
      }
      svg.setAttribute("height",y);
      svg.setAttribute("viewBox","0 0 "+w+" "+y);
      svg.firstElementChild.setAttribute("height",y);
    });
  }

  function comparison({root,v,t}) {
    const rows = v.datasets.roads.slice().sort((a,b)=>Number(b.featured)-Number(a.featured));
    const s=v.summary, none=t("无降速组","No declines","Không nhóm giảm");
    const note = panel(root);
    for (const key of ["before","after"]) {
      const scope = v.scope[key];
      const title = key==="before" ? t("原范围","Before","Trước") : t("新范围","After","Sau");
      node(note,"strong",title+" · "+period(...scope.hours)+" · "+(s[key+"_leader"] || none));
      node(note,"div",scope.previous_dates.map((d,i)=>date(d)+"→"+date(scope.current_dates[i])).join("  "),
        "font-size:11px;color:#52667b;word-spacing:4px;margin:1px 0 5px");
    }
    const controls=bar(root);
    const host=node(root,"div");
    const details=panel(root);
    const reason = code => code==="no_pair" ? t("无配对","No pairs","Thiếu cặp") :
      t("覆盖不足","Low coverage","Thiếu độ phủ");
    const names = rows.filter(r=>r.featured);
    let selected = -1, expanded = !names.length, refresh;
    const pick=choice(controls,t("比较道路","Compare road","So sánh đường"),
      [t("两榜首","Both leaders","Hai nhóm dẫn đầu"),...rows.map(x=>x.name)],0,i=>{
        selected=i-1;
        refresh();
      });
    const toggle=node(controls,"button");
    toggle.type="button";
    toggle.addEventListener("click",()=>{
      expanded=!expanded;
      selected=-1;
      pick.selectedIndex=0;
      refresh();
    });
    toggle.hidden=!names.length;
    if (!names.length) pick.options[0].textContent=t("全部道路","All roads","Mọi tuyến");
    const rank = n => n == null ? "—" : "#"+n;
    const fmt = (r,side) => r[side+"_reason"] ? reason(r[side+"_reason"]) :
      rank(r[side+"_rank"])+"  "+signed(r[side+"_drop"]);
    return responsive(host,w=>{
      refresh=()=>{
        host.replaceChildren();
        details.replaceChildren();
        toggle.textContent=expanded ? t("只看榜首","Leaders only","Chỉ nhóm đầu") :
          t("展开全部","Show all","Hiện tất cả");
        toggle.setAttribute("aria-expanded", String(expanded));
        const visible = selected>=0 ? [rows[selected]] : expanded ? rows : names;
        const vals=visible.flatMap(r=>[r.before_drop,r.after_drop]).filter(Number.isFinite);
        const lo=Math.min(0,...vals), hi=Math.max(0,...vals);
        const height=85, span=hi-lo || 1, x0=40,x1=w-40;
        const size=visible.length<=2 ? 115 : height;
        const svg=canvas(host,w,68+visible.length*size,t("路组降速变化","Change in speed loss","Thay đổi mức giảm tốc"));
        label(svg,4,15,period(...v.scope.before.hours),blue,"start",12,600);
        label(svg,w-4,15,period(...v.scope.after.hours),teal,"end",12,600);
        label(svg,w/2,15,"mph",ink,"middle",11,600);
        label(svg,w/2,34,t("# 名次   + 变慢   − 变快","# Rank   + Slower   − Faster","# Hạng   + Chậm   − Nhanh"),muted,"middle");
        visible.forEach((r,i)=>{
          const top=44+i*size;
          const valueY=val=>top+size-9-(val-lo)/span*(size-58);
          const g=draw(svg,"g",{});
          rect(g,0,top,w,size-2,i%2 ? white : pale,7);
          label(g,w/2,top+16,r.name,ink,"middle",12,650);
          label(g,6,top+33,fmt(r,"before"),blue,"start",12,600);
          label(g,w-6,top+33,fmt(r,"after"),teal,"end",12,600);
          rule(g,x0,valueY(0),x1,valueY(0),"#a7bac8").setAttribute("stroke-dasharray","3 3");
          label(g,x0-10,valueY(0)+3,"0",muted,"end",10);
          const a=r.before_drop,b=r.after_drop;
          if (a!=null && b!=null) rule(g,x0,valueY(a),x1,valueY(b),ink,1.8);
          if (a!=null) draw(g,"circle",{cx:x0,cy:valueY(a),r:4,fill:blue});
          if (b!=null) rect(g,x1-4,valueY(b)-4,8,8,teal,1);
          if (selected<0) {
            g.setAttribute("cursor","pointer");
            g.addEventListener("click",()=>{selected=rows.indexOf(r);pick.selectedIndex=selected+1;refresh();});
          }
        });
        label(svg,w/2,58+visible.length*size,t("端点共用降速刻度","Shared speed loss scale","Cùng thang giảm tốc"),muted,"middle");
        for(const r of selected>=0 ? visible : names) {
          node(details,"div",r.name+" · "+r.before_pairs+"/"+r.before_expected_pairs+
            " → "+r.after_pairs+"/"+r.after_expected_pairs);
        }
        node(details,"div",t("仅覆盖达标并降速的组有名次。","Only eligible declines are ranked.",
          "Chỉ xếp hạng nhóm đủ mẫu và giảm tốc."));
      };
      refresh();
    });
  }

  for (const kind of ["road_hour_grid","road_coverage"]) window.TCAViz.register(kind,matrix);
  window.TCAViz.register("advice_path",advice);
  window.TCAViz.register("scope_compare",comparison);
})();
