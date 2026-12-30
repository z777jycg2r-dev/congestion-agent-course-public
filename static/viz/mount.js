// No chart configuration or callback ever comes from the model.
(() => {
  'use strict';
  const renderers = new Map(), releases = new WeakMap();
  const titles = {
    weekly_rank:['测点周榜','Weekly sensor ranking','Xếp hạng cảm biến theo tuần'],
    weekly_profile:['最堵与增幅最大的时段','Peak congestion vs. largest increase','Giờ ùn tắc nhất và giờ tăng mạnh nhất'],
    score_pairs:['逐槽配对与指数换算','Matched slots & score calibration','Ghép cặp và quy đổi chỉ số'],
    forecast_trace:['逐点历史回测','Forecast vs. observations','Dự báo và quan trắc'],
    forecast_metrics:['预测误差与时距','Error by forecast horizon','Sai số theo thời hạn dự báo'],
    road_hour_grid:['逐日降速与小时分布','Speed loss by date and hour','Mức giảm tốc theo ngày và giờ'],
    road_coverage:['有效样本覆盖率','Paired sample coverage','Độ phủ mẫu ghép cặp'],
    advice_path:['疏导建议与核实条件','Options & evidence to verify','Phương án và điều kiện cần xác minh'],
    scope_compare:['筛选前后的道路排名','Roads before and after filtering','Xếp hạng trước và sau khi lọc']
  };
  const labels = {
    hourly:['逐时','Hours','Theo giờ'],daily:['逐日','Days','Theo ngày'],ranking:['排名','Rank','Xếp hạng'],
    metrics:['误差','Errors','Sai số'],points:['回测点','Targets','Điểm kiểm thử'],splits:['数据划分','Splits','Chia tập'],
    stations:['单站','Station','Trạm'],sensors:['测点','Sensors','Cảm biến'],roads:['道路','Roads','Đường'],
    speed_hourly:['逐时速度','Hourly speed','Tốc độ theo giờ'],speed_daily:['逐日速度','Daily speed','Tốc độ theo ngày'],
    slots:['配对槽','Paired slots','Cặp thời điểm'],curve:['标尺','Scale','Thang đo'],cells:['日期与小时','Date × hour','Ngày × giờ'],
    requirements:['待核实','Prerequisites','Điều kiện'],options:['措施','Options','Phương án'],paths:['路径','Paths','Liên kết'],citations:['依据','Evidence','Bằng chứng'],
    hour:['小时','Hour','Giờ'],pairs:['配对数','Pairs','Số cặp'],reason:['原因','Reason','Lý do'],sensor:['测点','Sensor','Cảm biến'],
    rank:['名次','Rank','Hạng'],possible:['应有','Expected','Dự kiến'],expected:['应有','Expected','Dự kiến'],eligible:['合格','Eligible','Đạt'],
    missing:['缺测','Missing','Thiếu'],date0:['基准日','W0 date','Ngày W0'],date1:['对比日','W1 date','Ngày W1'],
    previous:['前周','Previous','Tuần trước'],current:['后周','Recent','Tuần sau'],drop:['降速','Loss','Mức giảm'],coverage:['覆盖率','Coverage','Độ phủ'],
    observed:['实测','Observed','Quan trắc'],persistent:['持续值','Persistence','Duy trì'],hist_mean:['历史均值','Historical mean','Trung bình lịch sử'],
    target_time:['目标时刻','Target','Thời điểm đích'],origin_time:['起报','Origin','Khởi báo'],horizon_min:['时距 (min)','Horizon (min)','Thời hạn (min)'],
    method:['方法','Method','Phương pháp'],no_pair:['缺配','No pair','Thiếu cặp'],insufficient_coverage:['覆盖不足','Low coverage','Thiếu dữ liệu']
  };
  Object.assign(labels,{
    raw0:['W0 原始速度','W0 speeds','Tốc độ W0'],raw1:['W1 原始速度','W1 speeds','Tốc độ W1'],
    weekday:['星期 (周一=0)','Day (Mon=0)','Thứ (T2=0)'],slot:['时槽','Slot','Ô giờ'],score:['指数','Score','Điểm'],speed:['速度','Speed','Tốc độ'],
    paired_w0:['配对 W0','Paired W0','Ghép W0'],paired_w1:['配对 W1','Paired W1','Ghép W1'],delta:['增幅','Change','Chênh lệch'],
    delta_eligible:['增幅合格','Eligible for change','Đủ điều kiện so sánh'],drop_pct:['降幅 %','Loss %','Mức giảm %'],
    previous_date:['前周日期','Previous date','Ngày tuần trước'],current_date:['后周日期','Recent date','Ngày tuần sau'],
    previous_count:['前周读数','Prior readings','Mẫu tuần trước'],current_count:['后周读数','Recent readings','Mẫu tuần sau'],
    expected_pairs:['应有配对','Expected pairs','Cặp dự kiến'],previous_qualified:['前周合格','Qualified W0','Đạt tuần trước'],current_qualified:['后周合格','Qualified W1','Đạt tuần sau'],
    days_down:['变慢日','Slower days','Ngày chậm'],days_total:['可比日','Comparable days','Ngày so sánh'],
    persistent_abs_error:['持续值绝对误差','Absolute persistence error','Sai số tuyệt đối duy trì'],
    hist_mean_abs_error:['均值绝对误差','Absolute mean error','Sai số tuyệt đối trung bình'],
    train_n:['训练样本','Training n','Mẫu huấn luyện'],common_n:['共同样本','Shared n','Mẫu chung'],same_sample:['同一样本','Same sample','Cùng mẫu'],
    incomplete_pairs:['配对不全','Incomplete pairs','Thiếu cặp'],insufficient_samples:['读数不足','Too few readings','Thiếu mẫu'],
    name:['路组','Road group','Nhóm đường'],featured:['榜首组','Leader group','Nhóm đứng đầu'],
    phase:['阶段','Phase','Giai đoạn'],start_time:['起点','Start','Bắt đầu'],end_time:['终点不含','End (exclusive)','Kết thúc (không gồm)'],
    train:['训练','Training','Huấn luyện'],validation:['验证','Validation','Xác thực'],test:['测试','Test','Kiểm thử'],
    card:['依据卡','Evidence card','Thẻ chứng cứ'],title:['标题','Title','Tiêu đề'],actionable:['可执行','Actionable','Có thể thi hành'],text:['内容','Text','Nội dung'],source:['来源','Source','Nguồn'],measure:['措施','Option','Phương án'],observation:['观测','Observation','Quan trắc']
  });
  for(const key of ['rank','drop','pairs','expected_pairs','coverage','reason']){
    for(const prefix of ['before','after']) labels[prefix+'_'+key]=labels[key].map((x,i)=>(prefix==='before'?['原','Before · ','Trước · ']:['新','After · ','Sau · '])[i]+x);
  }
  function el(p, tag, text, cls) {
    const n=document.createElement(tag);
    if(text!=null)n.textContent=text;
    if(cls)n.className=cls;
    p.append(n);
    return n;
  }
  function button(p,text,fn) {
    const n=el(p,'button',text);
    n.type='button';n.onclick=fn;return n;
  }
  function destroy(container) {
    for(const node of [...container.querySelectorAll('.tca-chart')].reverse()){
      releases.get(node)?.();releases.delete(node);
    }
  }
  const field = v => {
    const s=Array.isArray(v)?JSON.stringify(v):String(v??'');
    return '"'+(typeof v==='string' && /^[\s]*[=+@-]/.test(s)?"'":"")+s.replaceAll('"','""')+'"';
  };
  function csv(v) {
    const entries=Object.entries(v.datasets);
    const keys=[...new Set(entries.flatMap(([,rows])=>rows.flatMap(Object.keys)))];
    return [['dataset','result_ids','unit',...keys],...entries.flatMap(([name,rows])=>rows.map(r=>
      [name,v.source.result_ids.join('|'),name.startsWith('speed_')?'mph':v.scope.unit,...keys.map(k=>r[k])]))]
      .map(row=>row.map(field).join(',')).join('\r\n');
  }
  function save(blob,name) {
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),10000);
  }
  function mount(holder,v,lang,session) {
    if(!v||v.version!=='viz.v1'||!Object.hasOwn(titles,v.kind))return;
    const t=(zh,en,vi)=>lang==='vi'?vi:lang==='en'?en:zh;
    const label=k=>Object.hasOwn(labels,k)?t(...labels[k]):k;
    const box=el(holder,'section',null,'tca-chart');
    box.dataset.kind=v.kind;box.lang=lang;box.dataset.noi18n='';
    const sheet=el(box,'div',null,'tc-sheet');
    const s=v.scope,range=s.after||s;
    const title=t(...titles[v.kind]);
    box.setAttribute('aria-label',title);
    const dates=range.w0||range.previous_dates||[], other=range.w1||range.current_dates||[];
    const period=days=>days.length>1?days[0]+' – '+days.at(-1):days[0];
    const time=a=>a.map(h=>String(h).padStart(2,'0')+':00').join('–');
    const interval=dates.length?[period(dates),period(other)].join(' → '):'['+s.start_time?.replace('T',' ')+', '+s.end_time?.replace('T',' ')+')';
    const entity=['road','sensor'].includes(s.entity_type)?s.entity_id:'';
    el(sheet,'div',[entity,range.hours?time(range.hours):null,s.sensor].filter(Boolean).join('  ·  '),'tc-badge');
    el(sheet,'h3',title);
    const unit=s.unit==='mph'?t('降速 = 前周 − 后周 · mph','Loss = previous − recent · mph','Giảm = tuần trước − tuần sau · mph'):
      s.w0?t('指数点 · Δ = W1 − W0','Score points · Δ = W1 − W0','Điểm · Δ = W1 − W0'):t('指数点','Score points','Điểm chỉ số');
    el(sheet,'div',[(dates.length||s.start_time)?interval:'',unit].filter(Boolean).join('   ·   '),'tc-range');
    const panel=el(sheet,'div',null,'tc-panel');
    const source=t('历史观测 · 原始钟面','Historical data · source clock','Dữ liệu lịch sử · giờ nguồn');
    el(sheet,'div','METR-LA  /  '+source+'  ·  '+v.source.data_revision,'tc-source');
    const tools=el(box,'div',null,'tc-actions');
    const info=el(box,'div',null,'tc-expand');info.hidden=true;
    const next=el(box,'div',null,'tc-next');
    const stale=t('结果已过期或不可用，请重新查询。','Result expired or unavailable. Run the query again.','Kết quả hết hạn hoặc không có. Hãy truy vấn lại.');
    let sequence=0;
    async function ask(action,value) {
      const serial=++sequence;
      const req={action,value,ref:v.source.result_ids.at(-1),revision:v.source.data_revision};
      destroy(next);next.textContent='…';
      try {
        const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({session_id:session,inspect_view:req,lang})});
        if(serial!==sequence||!box.isConnected)return;
        if(!r.ok)throw Error();
        const d=await r.json();next.replaceChildren();
        if(action==='locate' && d.sensor===value){
          location.assign('/la-real-map?'+new URLSearchParams({sensor:value,lang}));return;
        }
        mount(next,d.visualizations[0],lang,session);
      } catch { next.textContent=stale; }
    }
    function table() {
      const picker=el(info,'select');picker.setAttribute('aria-label',t('数据集','Dataset','Tập dữ liệu'));
      const names=Object.keys(v.datasets);
      const first={forecast_trace:'points',forecast_metrics:'metrics',road_coverage:'stations'}[v.kind];
      for(const name of names)el(picker,'option',label(name)).value=name;
      if(first)picker.value=first;
      const wrap=el(info,'div',null,'tc-table');wrap.tabIndex=0;
      picker.onchange=()=>{
        wrap.replaceChildren();
        const rows=v.datasets[picker.value],cols=[...new Set(rows.flatMap(Object.keys))];
        const grid=el(wrap,'table'),head=el(el(grid,'thead'),'tr'),body=el(grid,'tbody');
        cols.forEach(k=>{const n=el(head,'th',label(k));n.scope='col';n.title=k;});
        for(const row of rows){
          const tr=el(body,'tr');
          for(const k of cols){
            const x=row[k];el(tr,'td',x==null?'—':Array.isArray(x)?x.map(y=>y??'—').join(' · '):
               typeof x==='boolean'?x?t('是','Yes','Có'):t('否','No','Không'):label(String(x)));
          }
        }
      };picker.onchange();
    }
    function toggle(text,build) {
      const b=button(tools,text,()=>{
        const visible=info.dataset.key===text&&!info.hidden;
        info.replaceChildren();info.dataset.key=text;info.hidden=visible;
        for(const btn of tools.querySelectorAll('[aria-expanded]'))btn.setAttribute('aria-expanded','false');
        if(!visible){b.setAttribute('aria-expanded','true');build();}
      });b.setAttribute('aria-expanded','false');
    }
    toggle(t('数据表','Data','Dữ liệu'),table);
    toggle(t('查看方法','Method','Phương pháp'),()=>{
      const note=s.w0?t('同星期、同一刻钟配对。正值为恶化。并列峰取最早。','Matched weekdays and 15-minute slots. Positive = worse. Earliest tied peak.','Ghép theo thứ và mỗi 15 phút. Dương là xấu hơn. Đồng hạng lấy giờ sớm nhất.'):
        s.historical_backtest?t('全库定标包含测试期，历史均值只用训练期。仅供历史回测。','The archive-wide scale includes test dates. Historical means use training slots only. Backtest only.','Thang điểm dùng toàn bộ dữ liệu, kể cả kỳ kiểm thử. Trung bình lịch sử chỉ dùng tập huấn luyện. Chỉ kiểm thử.'):
        t('测点小时至少10/12个读数有效。路组和候选小时各自要求60%配对覆盖。速度和时区未经原文件确认。','At least 10/12 readings per station-hour. Group and peak eligibility require 60% separately. Units and time zone unconfirmed.','Mỗi giờ cần 10/12 mẫu. Nhóm và giờ đỉnh cần 60% riêng. Đơn vị và múi giờ chưa xác nhận.');
      el(info,'p',note);el(info,'code',v.source.algorithm+' · '+v.source.result_ids.join(' → '));
    });
    toggle(t('导出','Export','Xuất'),()=>{
      el(info,'div',t('PNG 当前视图 · CSV / JSON 全范围','PNG current view · CSV / JSON full scope','PNG hiện tại · CSV / JSON toàn phạm vi'));
      const group=el(info,'div',null,'tc-tools'),name=v.kind+'-'+v.id.split('/').at(-1);
      button(group,'CSV',()=>save(new Blob(['\ufeff'+csv(v)],{type:'text/csv;charset=utf-8'}),name+'.csv'));
      button(group,'JSON',()=>save(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}),name+'.json'));
      button(group,'PNG ×2',async()=>{
        try{
          const blob=await window.htmlToImage.toBlob(sheet,{backgroundColor:'#fff',pixelRatio:2,skipFonts:true});
          if(!blob)throw Error();save(blob,name+'.png');
        } catch {el(info,'p',t('图片生成失败，请下载数据。','PNG unavailable. Download data instead.','Không tạo được PNG. Hãy tải dữ liệu.'));}
      });
    });
    const switcher=el(tools,'select');switcher.setAttribute('aria-label',t('图表语言','Chart language','Ngôn ngữ biểu đồ'));
    ['zh','en','vi'].forEach(code=>el(switcher,'option',code.toUpperCase()).value=code);
    switcher.value=lang;switcher.style.marginLeft='auto';
    switcher.onchange=()=>{destroy(holder);holder.replaceChildren();mount(holder,v,switcher.value,session);};
    if(v.kind.startsWith('forecast_')){
      const group=el(sheet,'div',null,'tc-tools');sheet.insertBefore(group,panel);
      for(const n of [15,30,60])button(group,n+' min',()=>ask('horizon',n));
    }
    if(v.kind==='road_coverage'){
      const pick=el(tools,'select');pick.setAttribute('aria-label',label('sensor'));
      v.datasets.sensors.forEach(row=>el(pick,'option',row.sensor).value=row.sensor);
      pick.value=s.sensor;button(tools,t('查此站','Inspect','Xem trạm'),()=>ask('station',pick.value));
    }
    try {
      const cleanup=renderers.get(v.kind)({root:panel,v,t,lang,ask});
      if(typeof cleanup==='function')releases.set(box,cleanup);
    } catch {
      panel.textContent=t('图形暂不可用','Chart unavailable','Không có biểu đồ');
      info.hidden=false;table();
    }
  }
  window.TCAViz={mount,destroy,register:(k,render)=>renderers.set(k,render)};
})();
