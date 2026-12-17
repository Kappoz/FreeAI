const messagesEl=document.querySelector('#messages'),form=document.querySelector('#form'),input=document.querySelector('#input'),send=document.querySelector('#send'),statusEl=document.querySelector('#status'),modelSelect=document.querySelector('#modelSelect');
const settingsButton=document.querySelector('#settings'),settingsOverlay=document.querySelector('#settingsOverlay'),closeSettings=document.querySelector('#closeSettings'),themeSelect=document.querySelector('#themeSelect'),explainToggle=document.querySelector('#explainToggle');
const onPages=location.hostname.endsWith('.github.io');
let history=[],busy=false,useWeb=false;
let preferredModel=localStorage.getItem('asteriaModel')||'asteria-1-pleiades';
if(![...modelSelect.options].some(option=>option.value===preferredModel)){const option=document.createElement('option');option.value=preferredModel;option.textContent=preferredModel;modelSelect.append(option)}
modelSelect.value=preferredModel;
modelSelect.addEventListener('change',()=>{preferredModel=modelSelect.value;localStorage.setItem('asteriaModel',preferredModel)});
if(!onPages)document.querySelector('#connect').hidden=true;
function applyTheme(theme){const selected=theme==='dark'?'dark':'light';document.documentElement.dataset.theme=selected;themeSelect.value=selected;localStorage.setItem('asteriaTheme',selected);document.querySelector('meta[name="theme-color"]').content=selected==='dark'?'#17131c':'#7952a6'}
applyTheme(localStorage.getItem('asteriaTheme'));
explainToggle.checked=localStorage.getItem('asteriaBriefExplanation')!=='false';
explainToggle.addEventListener('change',()=>localStorage.setItem('asteriaBriefExplanation',String(explainToggle.checked)));
settingsButton.onclick=()=>{settingsOverlay.hidden=false;themeSelect.focus()};
function hideSettings(){settingsOverlay.hidden=true;settingsButton.focus()}
closeSettings.onclick=hideSettings;
settingsOverlay.addEventListener('click',e=>{if(e.target===settingsOverlay)hideSettings()});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!settingsOverlay.hidden)hideSettings()});
themeSelect.addEventListener('change',()=>applyTheme(themeSelect.value));
function apiBase(){return onPages?(localStorage.getItem('freeaiServer')||''):''}
function addMessage(role,text,extra=''){
  const el=document.createElement('div');el.className=`msg ${role} ${extra}`;
  if(role==='assistant'){const label=document.createElement('div');label.className='label';label.textContent=modelSelect.options[modelSelect.selectedIndex]?.textContent||'ASTERIA';el.append(label)}
  const body=document.createElement('div');body.textContent=text;el.append(body);messagesEl.append(el);messagesEl.scrollTop=messagesEl.scrollHeight;return el;
}
function addActivity(){
  const el=document.createElement('div');el.className='msg assistant typing';
  const label=document.createElement('div');label.className='label';label.textContent=modelSelect.options[modelSelect.selectedIndex]?.textContent||'ASTERIA';el.append(label);
  const details=document.createElement('details');details.className='activity';details.open=true;
  const summary=document.createElement('summary');summary.textContent='Getting ready…';details.append(summary);
  const steps=document.createElement('ul');steps.className='activity-steps';details.append(steps);el.append(details);
  const reply=document.createElement('div');reply.className='streamed-reply';el.append(reply);
  messagesEl.append(el);messagesEl.scrollTop=messagesEl.scrollHeight;
  return {el,details,summary,steps,reply};
}
async function check(){
  if(onPages&&!apiBase()){statusEl.textContent='Connect your VPS to chat';document.querySelector('.live').classList.remove('on');return}
  try{const s=await(await fetch(`${apiBase()}/api/status`)).json();if(Array.isArray(s.models)&&s.models.length){const available=new Set(s.models.map(m=>m.id));modelSelect.replaceChildren(...s.models.map(m=>{const option=document.createElement('option');option.value=m.id;option.textContent=m.name;return option}));modelSelect.value=available.has(preferredModel)?preferredModel:(available.has(s.modelId)?s.modelId:s.models[0].id)}statusEl.textContent=s.ready?'Server ready':s.training?'Learning…':'Model is starting';document.querySelector('.live').classList.toggle('on',s.ready)}
  catch{statusEl.textContent=onPages?'VPS offline or address is wrong':'Asteria server is offline';document.querySelector('.live').classList.remove('on')}
}
check();setInterval(check,15000);
async function wikiLookup(query){
  const params=new URLSearchParams({action:'opensearch',search:query,limit:'1',namespace:'0',format:'json',origin:'*'});
  const search=await(await fetch(`https://en.wikipedia.org/w/api.php?${params}`)).json();
  if(!search[1]?.length)throw Error('No Wikipedia result found. Try a shorter topic.');
  const title=search[1][0],p=new URLSearchParams({action:'query',prop:'extracts',exintro:'1',explaintext:'1',exchars:'1800',titles:title,format:'json',origin:'*'});
  const result=await(await fetch(`https://en.wikipedia.org/w/api.php?${p}`)).json();const page=Object.values(result.query.pages)[0];
  return {title,text:page.extract||'',source:`https://en.wikipedia.org/wiki/${encodeURIComponent(title.replaceAll(' ','_'))}`};
}
async function submit(text){
  if(busy||!text.trim())return;let content=text.trim();document.querySelector('.welcome')?.remove();addMessage('user',content);input.value='';input.style.height='auto';busy=true;send.disabled=true;const activity=addActivity(),wait=activity.el;
  function setActivity(message){activity.summary.textContent=message;const step=document.createElement('li');step.textContent=message;activity.steps.append(step);messagesEl.scrollTop=messagesEl.scrollHeight}
  try{
    if(content.toLowerCase().startsWith('/learn ')){
      const article=await wikiLookup(content.slice(7).trim());const learned=JSON.parse(localStorage.getItem('freeaiLearned')||'[]');learned.unshift(article);localStorage.setItem('freeaiLearned',JSON.stringify(learned.slice(0,5)));wait.remove();addMessage('assistant',`Saved “${article.title}” in this browser. I can use it as context in later chats here. ${article.source}`);return;
    }
    const learned=JSON.parse(localStorage.getItem('freeaiLearned')||'[]');let context=learned.map(a=>`${a.title}: ${a.text}`).join('\n').slice(0,1200);
    if(useWeb||content.toLowerCase().startsWith('/web ')){const query=content.toLowerCase().startsWith('/web ')?content.slice(5).trim():content;setActivity('Searching Wikipedia…');const article=await wikiLookup(query);context+=`\n${article.title}: ${article.text} Source: ${article.source}`;content=query}
    history.push({role:'user',content});
    const response=await fetch(`${apiBase()}/api/chat`,{method:'POST',headers:{'Content-Type':'application/json','Accept':'text/event-stream'},body:JSON.stringify({messages:history,web:useWeb,context,model:modelSelect.value,explain:explainToggle.checked,stream:true})});
    if(response.headers.get('content-type')?.includes('text/event-stream')&&response.body){
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',finished=false;
      function handleFrame(frame){
        const line=frame.split(/\r?\n/).find(item=>item.startsWith('data:'));if(!line)return;
        let event;try{event=JSON.parse(line.slice(5).trim())}catch{return}
        if(event.type==='status')setActivity(event.message);
        else if(event.type==='chunk'){activity.reply.append(document.createTextNode(event.text));messagesEl.scrollTop=messagesEl.scrollHeight}
        else if(event.type==='error')throw Error(event.error||'Asteria could not answer.');
        else if(event.type==='done'){
          finished=true;activity.reply.textContent=event.reply||activity.reply.textContent;activity.summary.textContent='Reply complete';wait.classList.remove('typing');history.push({role:'assistant',content:event.reply||activity.reply.textContent});
        }
      }
      try{
        while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});const frames=buffer.split(/\r?\n\r?\n/);buffer=frames.pop()||'';for(const frame of frames)handleFrame(frame)}
        buffer+=decoder.decode();if(buffer.trim())handleFrame(buffer);
      }catch(error){await reader.cancel();throw error}
      if(!finished){
        const partial=activity.reply.textContent.trim();
        if(!partial)throw Error('Asteria connection ended before the reply started.');
        activity.summary.textContent='Partial reply · connection ended';
        const note=document.createElement('li');note.textContent='The connection closed before generation finished; the text above is the partial reply.';activity.steps.append(note);
        wait.classList.remove('typing');history.push({role:'assistant',content:partial});
      }
    }else{
      const raw=await response.text();let data;try{data=JSON.parse(raw)}catch{}
      if(!data||typeof data!=='object'){const detail=raw.replace(/<[^>]*>/g,' ').replace(/\s+/g,' ').trim().slice(0,220);throw Error(`Asteria server error (${response.status})${detail?`: ${detail}`:''}`)}
      if(!response.ok)throw Error(data.error||`Asteria server error (${response.status})`);
      activity.reply.textContent=data.reply;activity.summary.textContent='Reply complete';wait.classList.remove('typing');history.push({role:'assistant',content:data.reply});
    }
  }catch(e){wait.remove();addMessage('assistant',e.message,'error')}
  finally{busy=false;send.disabled=false;input.focus();check()}
}
form.addEventListener('submit',e=>{e.preventDefault();submit(input.value)});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,180)+'px'});
document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>submit(b.textContent));
document.querySelector('#newchat').onclick=()=>{history=[];messagesEl.innerHTML='';location.reload()};
document.querySelector('#clear').onclick=()=>{history=[];location.reload()};
document.querySelector('#webtoggle').onclick=e=>{e.preventDefault();useWeb=!useWeb;e.target.textContent=useWeb?'Web lookup on · click to turn off':'Use web lookup'};
document.querySelector('#connect').onclick=()=>{
  const current=apiBase();const address=prompt('Enter the HTTPS address of your Asteria server (example: https://ai.example.com):',current);
  if(address===null)return;const clean=address.trim().replace(/\/+$/,'');
  if(!clean.startsWith('https://')){alert('The GitHub Pages site needs an HTTPS server address.');return}
  localStorage.setItem('freeaiServer',clean);check();
};
