// One IndexedDB transaction commits a turn and its conversation title together.
const conversationDB = new Promise((resolve, reject) => {
  const selectedDataset = JSON.parse(sessionStorage.getItem('traffic.uploadedDataset') || 'null');
  const open = indexedDB.open('traffic-conversations'+(selectedDataset?'-'+selectedDataset.id:''), 1);
  open.onupgradeneeded = () => {
    const db = open.result;
    db.createObjectStore('threads', {keyPath:'id'});
    db.createObjectStore('turns', {keyPath:'sequence', autoIncrement:true}).createIndex('thread','thread');
  };
  open.onsuccess = () => resolve(open.result);
  open.onerror = () => reject(open.error);
});
conversationDB.catch(()=>{});

async function readRecords(store, index, key) {
  const db = await conversationDB;
  return new Promise((resolve,reject) => {
    const source = db.transaction(store).objectStore(store);
    const read = index ? source.index(index).getAll(key) : source.getAll();
    read.onsuccess = () => resolve(read.result);
    read.onerror = () => reject(read.error);
  });
}
function historyNotice(){
  document.getElementById('historyStatus').textContent = threadLabel('本机历史存储不可用','Local history is unavailable','Không thể truy cập lịch sử trên thiết bị này');
}
function threadLabel(zh,en,vi){return LANG==='zh'?zh:LANG==='en'?en:vi;}
// Page memory only. Nothing in this map is part of an IndexedDB turn.
const threadExtras = new Map();
function activateThread(id){
  if(id===SESSION_ID)return;
  if(imageDraft)setImageDraft(null);
  uploadLifetime.abort();
  uploadLifetime=new AbortController();
  if(HISTORY.length && (attachedFiles.length || DIAG_JS_ERRORS.length)){
    threadExtras.set(SESSION_ID,{files:attachedFiles,errors:DIAG_JS_ERRORS});
  }
  SESSION_ID=id || ('s-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2));
  const saved=threadExtras.get(SESSION_ID);
  threadExtras.delete(SESSION_ID);
  attachedFiles=saved?.files||[];
  DIAG_JS_ERRORS=saved?.errors||[];
  uploadInput.value='';
  uploadInput.disabled=false;
  showThreadFiles();
}
function showThreadFiles(){
  uploadStatus.textContent=attachedFiles.length?
    attachedFiles.at(-1).name+' · '+threadLabel('附件数','Attachments','Tệp đính kèm')+' '+attachedFiles.length:
    (selectedDataset?.label||'');
}
async function persistTurn(id, title, turn){
  try{
    const db=await conversationDB;
    await new Promise((resolve,reject)=>{
      const tx=db.transaction(['threads','turns'],'readwrite');
      tx.objectStore('threads').put({id,title:title.slice(0,80),updated:Date.now()});
      tx.objectStore('turns').add({thread:id,...turn});
      tx.oncomplete=resolve;
      tx.onabort=()=>reject(tx.error);
    });
    await listThreads();
  }catch(e){historyNotice();}
}
function labelThreadDelete(del){
  const label=threadLabel('删除这条历史','Delete this conversation','Xóa hội thoại này');
  del.title=label;
  del.setAttribute('aria-label',label);
}
async function listThreads(){
  const items=await readRecords('threads');
  const list=document.getElementById('threadList');
  list.replaceChildren();
  for(const item of items.sort((a,b)=>b.updated-a.updated)){
    const row=document.createElement('div');
    row.className='thread-row';
    const button=document.createElement('button');
    button.type='button';button.className='thread-open';button.textContent=item.title;button.title=item.title;
    button.setAttribute('aria-current',String(item.id===SESSION_ID));
    button.onclick=()=>switchThread(item.id);
    row.append(button);
    // 2026-12-14：逐条删除。此前这里只 append 了"打开"按钮，没有任何删除入口。
    const del=document.createElement('button');
    del.type='button';del.className='thread-del';del.textContent='×';
    labelThreadDelete(del);
    del.onclick=(ev)=>deleteThread(item.id,ev);
    row.append(del);
    list.append(row);
  }
}
async function deleteThread(id, ev){
  if(ev){ev.preventDefault();ev.stopPropagation();}
  if(!id||switchingThread)return;
  const ask=threadLabel('删除这条历史对话？只删本机保存的这一条，删除后不可恢复。',
                        'Delete this conversation? It is stored only on this device and cannot be recovered.',
                        'Xóa hội thoại này? Chỉ lưu trên máy này và không thể khôi phục.');
  if(!confirm(ask))return;
  try{
    const db=await conversationDB;
    await new Promise((resolve,reject)=>{
      const tx=db.transaction(['threads','turns'],'readwrite');
      tx.objectStore('threads').delete(id);
      const cursor=tx.objectStore('turns').index('thread').openCursor(IDBKeyRange.only(id));
      cursor.onsuccess=()=>{const c=cursor.result;if(c){c.delete();c.continue();}};
      tx.oncomplete=resolve;
      tx.onabort=()=>reject(tx.error);
    });
    // 删的正是当前会话：换一个新会话号并清空对话区，避免"看着已经删了、
    // 其实还在往已删会话里写"这种状态。
    if(id===SESSION_ID){
      HISTORY=[];
      activateThread(null);
      roadDraft={};PENDING_Q='';PENDING_DQ='';t.value='';
      try{sessionStorage.setItem('congSid',SESSION_ID);sessionStorage.removeItem('congRoadDraft');}catch(e){}
      if(typeof setView==='function')setView('agent');
      if(typeof redrawConversation==='function')redrawConversation();
    }
    threadExtras.delete(id);
    await listThreads();
  }catch(e){historyNotice();}
}
let switchingThread=false;
async function switchThread(id){
  if(send.disabled||switchingThread||!CURINFO)return;
  switchingThread=true;
  try{
    await lastSave;
    const turns=id ? await readRecords('turns','thread',id) : [];
    activateThread(id);
    HISTORY=turns.map(({q,dq,d})=>({q,dq,d}));
    roadDraft=HISTORY.at(-1)?.d.result?.road_search||{};
    try{sessionStorage.setItem('congSid',SESSION_ID);sessionStorage.setItem('congRoadDraft',JSON.stringify(roadDraft));}catch(e){}
    t.value='';PENDING_Q='';PENDING_DQ='';
    setView('agent');
    redrawConversation();
    await listThreads();
    if(matchMedia('(max-width:860px)').matches){
      document.body.classList.add('aside-collapsed');
      document.getElementById('asideToggle').setAttribute('aria-expanded','false');
    }
    t.focus();
  }catch(e){historyNotice();}finally{switchingThread=false;}
}
async function restoreThreads(){
  try{
    const turns=await readRecords('turns','thread',SESSION_ID);
    HISTORY=turns.map(({q,dq,d})=>({q,dq,d}));
    if(turns.length)roadDraft=turns.at(-1).d.result?.road_search||{};
    await listThreads();
  }catch(e){historyNotice();}
}
