// One historical forecast identity is shared by chat, dashboard and the map.
const ForecastReplay = (() => {
  const fields=['forecast','sensor','date','time','minutes'];
  const paths={map:'/la-real-map',dashboard:'/dashboard'};
  const language=()=>document.documentElement.lang.split('-')[0];
  const t=(zh,en,vi)=>({en,vi}[language()]||zh);
  function params(search){
    return Object.fromEntries(fields.filter(k=>search.has(k)).map(k=>[k,search.get(k)]));
  }
  function url(target,p){return paths[target]+'?'+new URLSearchParams(p);}
  function link(name,href){
    const a=document.createElement('a');a.textContent=name;a.href=href;return a;
  }
  function navigation(p){
    const nav=document.querySelector('header.site-head nav');
    if(!nav)return;
    for(const a of nav.querySelectorAll('a')){
      const target=Object.keys(paths).find(k=>paths[k]===new URL(a.href).pathname);
      if(target)a.href=p?url(target,p):paths[target];
    }
  }
  const cache=new Map();
  function get(p){
    const key=new URLSearchParams(p).toString();
    if(!cache.has(key)){
      if(cache.size>=30)cache.delete(cache.keys().next().value);
      cache.set(key,fetch('/api/forecast_replay?'+key).then(r=>{
        if(!r.ok)throw Error('HTTP '+r.status);return r.json();
      }).catch(e=>{cache.delete(key);throw e;}));
    }
    return cache.get(key);
  }
  function text(tag,value){const e=document.createElement(tag);e.textContent=value;return e;}
  const names=()=>[t('模型预测','Forecast','Dự báo'),t('事后实测','Observed later','Thực đo'),t('基线','Baseline','Mốc so sánh')];
  const colors=['#186b76','#ab3047','#806d4f'];
  function chart(r){
    const fig=document.createElement('figure'), rows=r.series;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 480 165');
    const keys=['forecast','actual','baseline'];
    const top=Math.max(1,...rows.flatMap(v=>keys.map(k=>v[k]||0)))*1.08;
    function mark(tag,attrs,label){
      const n=document.createElementNS(svg.namespaceURI,tag);
      for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
      if(label!==undefined)n.textContent=label;
      svg.append(n);return n;
    }
    const x=i=>34+i*420/(rows.length-1),y=v=>134-116*v/top;
    for(const v of [0,top/2,top]){
      mark('line',{x1:34,x2:454,y1:y(v),y2:y(v),stroke:'#dbe2e7'});
      mark('text',{x:30,y:y(v)+4,'text-anchor':'end'},Math.round(v));
    }
    const selected=rows.findIndex(v=>r.params.minutes?String(v.minutes)===r.params.minutes:r.params.forecast==='volume' && v.time===r.params.time);
    if(selected>=0)mark('line',{x1:x(selected),x2:x(selected),y1:14,y2:134,stroke:'#a1abb6','stroke-dasharray':'3 3'});
    for(const [j,k] of keys.entries()){
      let path='',start=true;
      rows.forEach((v,i)=>{
        if(v[k]==null){start=true;return;}
        path+=(start?'M':'L')+x(i)+' '+y(v[k])+' ';start=false;
        const c=mark('circle',{cx:x(i),cy:y(v[k]),r:k==='baseline'?1.5:2.5,fill:colors[j]});
        const tip=document.createElementNS(svg.namespaceURI,'title');tip.textContent=v.time+' · '+names()[j]+' '+v[k];c.append(tip);
      });
      mark('path',{d:path,stroke:colors[j],fill:'none','stroke-width':2,'stroke-dasharray':j===2?'5 4':j===1?'2 2':'none'});
    }
    rows.forEach((v,i)=>{if(rows.length<=4 || i%6===0 || i===rows.length-1)
      mark('text',{x:x(i),y:154,'text-anchor':'middle'},v.time);});
    svg.setAttribute('role','img');svg.setAttribute('aria-label',names().join(' / ')+' · '+r.unit);
    const cap=document.createElement('figcaption');
    names().forEach((name,i)=>{const s=text('span',name);s.style.color=colors[i];cap.append(s);});
    fig.append(svg,cap);return fig;
  }
  function render(host,r,mode){
    host.replaceChildren();host.classList.add('forecast-view');
    if(!r.available){
      const msg=r.reason==='sample'?t('此时刻缺少回放样本，可另选日期或时间。','No replay sample at this time.','Không có mẫu tại thời điểm này.'):
        t('所选预测数据不可用。','The selected forecast is unavailable.','Dự báo đã chọn không có dữ liệu.');
      host.append(text('p',msg));
      if(!r.accuracy)return;
    }
    const p=r.params, volume=p.forecast==='volume';
    host.append(text('strong',t('历史预测回放','Historical forecast replay','Phát lại dự báo')+' · '+p.sensor));
    const selected=(r.accuracy||[]).filter(a=>!p.minutes || String(a.minutes)===p.minutes);
    const metric=text('p',t('测试集平均绝对误差','Test mean absolute error','Sai số tuyệt đối trung bình')+' · '+
      selected.map(a=>(a.minutes?'+'+a.minutes+' min ':'')+a.forest.toFixed(2)+' '+r.unit).join(' / '));
    host.append(metric);
    const content=document.createElement(mode==='compact'?'details':'div');
    if(mode==='compact')content.append(text('summary',t('曲线与精度','Curve and accuracy','Biểu đồ và độ chính xác')));
    if(r.available){
      content.append(text('p',t('起报','Issued','Lập dự báo')+' '+r.issued+(volume?' → '+p.date:'')+' · '+r.unit),chart(r));
      const table=document.createElement('details');table.append(text('summary',t('查看逐时数值','Forecast values','Giá trị dự báo')));
      const grid=document.createElement('table');
      for(const values of [[t('时间','Time','Giờ'),...names()],...r.series.map(s=>[s.time,s.forecast,s.actual??'—',s.baseline])]){
        const tr=grid.insertRow();for(const val of values)tr.insertCell().textContent=val;
      }
      table.append(grid);content.append(table);
    }
    selected.forEach(a=>content.append(text('small',(a.minutes?'+'+a.minutes+' min · ':'')+
      t('基线误差','Baseline MAE','MAE mốc')+' '+a.persistence.toFixed(2)+' '+r.unit+' · n='+a.n+
      (a.trend_accuracy!=null?' · '+t('趋势判对','Trend accuracy','Đúng xu hướng')+' '+a.trend_accuracy+'%':''))));
    if(volume)content.append(text('small',t('Glendale 匝道 · US-101 北向。原始文件缺少精确坐标。','Glendale ramp · US-101 N. Exact coordinates unavailable.','Nhánh Glendale · US-101 Bắc. Chưa có tọa độ chính xác.')));
    const nav=document.createElement('nav');
    if(mode!=='dashboard')nav.append(link(t('在看板查看','Dashboard','Bảng phân tích'),url('dashboard',p)));
    if(mode!=='map')nav.append(link(t('在地图查看','Map','Bản đồ'),url('map',p)));
    content.append(nav);host.append(content);
  }
  async function load(host,p,mode){
    const ticket=Symbol();host._forecastTicket=ticket;
    if(host.dataset.sensor!==String(p.sensor||'')){
      host.textContent=t('正在读取回放…','Loading replay…','Đang tải dự báo…');
      host.dataset.sensor=String(p.sensor||'');
    }
    try{
      const r=await get(p);
      if(ticket!==host._forecastTicket)return;
      render(host,r,mode);
      if(mode==='map')host.dispatchEvent(new CustomEvent('forecast-loaded',{detail:r}));
    }catch(e){
      if(ticket===host._forecastTicket)host.textContent=t('预测记录读取失败。','Forecast could not be loaded.','Không thể tải dự báo.');
    }
  }
  return {params,url,navigation,get,render,load,t};
})();
