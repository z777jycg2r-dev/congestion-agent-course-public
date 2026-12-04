// Optional MapLibre renderer for the LA street-map route. Sensor selection,
// time and the details card are shared with the offline street drawing.
(function () {
  if(forecastMode)return;
  const tools = document.getElementById('basemapTools');
  const container = document.getElementById('map');
  const style = document.getElementById('styleurl');
  const cdn = 'https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.0/dist/';
  let map = null;
  let marker = null;
  let library;
  let generation = 0;

  function resource(tag, url, parent) {
    return new Promise((resolve, reject) => {
      const el = document.createElement(tag);
      if (tag === 'script') el.src = url;
      else { el.rel = 'stylesheet'; el.href = url; }
      el.onload = resolve;
      el.onerror = () => { el.remove(); reject(new Error(url)); };
      parent.appendChild(el);
    });
  }
  function loadLibrary() {
    if (!library) {
      library = Promise.all([
        resource('link', '/vendor/maplibre-gl.css', document.head)
          .catch(() => resource('link', cdn + 'maplibre-gl.css', document.head)),
        resource('script', '/vendor/maplibre-gl.js', document.head)
          .catch(() => resource('script', cdn + 'maplibre-gl.js', document.head))
      ]).catch(err => { library = null; throw err; });
    }
    return library;
  }
  function pointsGeo() {
    return {type:'FeatureCollection', features:DATA.nodes.map((n,i) => ({
      type:'Feature', geometry:{type:'Point',coordinates:[n.lon,n.lat]},
      properties:{i, id:n.id, v:n.v[hour]}
    }))};
  }
  function linesGeo() {
    return {type:'FeatureCollection', features:DATA.edges.map(([a,b]) => {
      const first=DATA.nodes[a], last=DATA.nodes[b];
      const x=first.v[hour], y=last.v[hour];
      return {type:'Feature', geometry:{type:'LineString',coordinates:[
        [first.lon,first.lat],[last.lon,last.lat]]},properties:{v:x==null||y==null?null:(x+y)/2}};
    })};
  }
  const STEP_V=['case',['==',['get','v'],null],'#9aa3af',
    ['step',['number',['get','v']],'#2e9e5b',2,'#8bc34a',4,'#f0b429',6,'#ef7d31',8,'#d94747']];
  function highlight() {
    if (marker) { marker.remove(); marker=null; }
    if (selected===null) return;
    const n=DATA.nodes[selected];
    const ring=document.createElement('div');
    ring.className='selected-sensor-ring';
    ring.dataset.sensor=n.id;
    marker=new maplibregl.Marker({element:ring,anchor:'center'})
      .setLngLat([n.lon,n.lat]).addTo(map);
  }
  function centerOn(n) {
    map.jumpTo({center:[n.lon,n.lat],zoom:Math.max(12,map.getZoom())});
  }
  function updateSources() {
    if (!map.getSource('sensors')) return;
    map.getSource('sensors').setData(pointsGeo());
    map.getSource('links').setData(linesGeo());
  }
  function clearMap() {
    if (marker) { marker.remove(); marker=null; }
    streetMap=null;
    if (map) { const previous=map;map=null;previous.remove(); }
  }
  function offline(message) {
    generation++;
    clearMap();
    container.style.display='none';
    canvas.style.display='block';
    if(selected!==null){view.lon=DATA.nodes[selected].lon;view.lat=DATA.nodes[selected].lat;}
    resize();
    setStatus(message||'离线街道底图');
  }
  async function loadBasemap() {
    const url=style.value.trim();
    if (!url) {offline();return;}
    const current=++generation;
    setStatus('正在加载街道底图…');
    try {
      await loadLibrary();
      if(current!==generation)return;
      clearMap();
      container.style.display='block';
      map=new maplibregl.Map({container,style:url,center:fitCenter(),zoom:9.6,attributionControl:true});
      const instance=map;
      map.on('error',()=>{
        if(map===instance && !map.getLayer('sensors'))offline('在线底图未能载入，已显示离线街道。');
      });
      map.on('load',()=>{
        if(map!==instance)return;
        map.addSource('links',{type:'geojson',data:linesGeo()});
        map.addLayer({id:'links',type:'line',source:'links',
          layout:{visibility:document.getElementById('showedges').checked?'visible':'none'},
          paint:{'line-color':STEP_V,'line-opacity':0.35,'line-width':1.2}});
        map.addSource('sensors',{type:'geojson',data:pointsGeo()});
        map.addLayer({id:'sensors',type:'circle',source:'sensors',
          paint:{'circle-radius':5,'circle-color':STEP_V,'circle-stroke-color':'white','circle-stroke-width':1.2}});
        streetMap={centerOn,highlight,refresh:updateSources,resize:()=>map.resize()};
        canvas.style.display='none';
        map.resize();
        if(selected!==null){centerOn(DATA.nodes[selected]);highlight();}
        map.on('click',e=>{
          const hits=map.queryRenderedFeatures(e.point,{layers:['sensors']});
          let nearest=null, distance=Infinity;
          for(const feature of hits){
            const i=Number(feature.properties.i), n=DATA.nodes[i];
            const d=map.project([n.lon,n.lat]).dist(e.point);
            if(d<distance){nearest=i;distance=d;}
          }
          if(nearest!==null)select(nearest);
          else document.getElementById('closeSensor').click();
        });
        map.on('mouseenter','sensors',()=>{map.getCanvas().style.cursor='pointer';});
        map.on('mouseleave','sensors',()=>{map.getCanvas().style.cursor='';});
        setStatus('洛杉矶 · METR-LA · 2012');
      });
    } catch(err) {
      if(current===generation)offline('在线底图未能载入，已显示离线街道。');
    }
  }
  tools.hidden=false;
  style.value='https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json';
  document.getElementById('loadmap').onclick=loadBasemap;
  document.getElementById('backself').onclick=()=>offline();
  style.onkeydown=e=>{if(e.key==='Enter')loadBasemap();};
  document.getElementById('showedges').addEventListener('change',e=>{
    if(streetMap)map.setLayoutProperty('links','visibility',e.target.checked?'visible':'none');
  });
  for(const [id,action] of [['zin',()=>map.zoomIn()],['zout',()=>map.zoomOut()],
    ['zreset',()=>map.jumpTo({center:fitCenter(),zoom:9.6})]]){
    document.getElementById(id).addEventListener('click',e=>{
      if(streetMap){e.stopImmediatePropagation();action();}
    },true);
  }
  loadBasemap();
})();
