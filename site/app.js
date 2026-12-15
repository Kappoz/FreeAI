const messagesEl=document.querySelector('#messages'),form=document.querySelector('#form'),input=document.querySelector('#input'),send=document.querySelector('#send'),statusEl=document.querySelector('#status'),modelEl=document.querySelector('#model');
const API_BASE=location.hostname.endsWith('.github.io')?'http://127.0.0.1:8000':'';
let history=[],busy=false,useWeb=false;
function addMessage(role,text,extra=''){
  const el=document.createElement('div');el.className=`msg ${role} ${extra}`;
  if(role==='assistant'){const label=document.createElement('div');label.className='label';label.textContent='FREEAI';el.append(label)}
  const body=document.createElement('div');body.textContent=text;el.append(body);messagesEl.append(el);messagesEl.scrollTop=messagesEl.scrollHeight;return el;
}
async function check(){try{const s=await(await fetch(`${API_BASE}/api/status`)).json();modelEl.textContent=s.model;statusEl.textContent=s.training?'Learning in the background…':s.ready?'Model trained':`Untrained · ${s.characters.toLocaleString()} training characters`;document.querySelector('.live').classList.toggle('on',s.ready)}catch{statusEl.textContent='Start FreeAI on your PC to connect';modelEl.textContent='Local model'}}
check();setInterval(check,15000);
async function submit(text){
  if(busy||!text.trim())return;const content=text.trim();document.querySelector('.welcome')?.remove();addMessage('user',content);history.push({role:'user',content});input.value='';input.style.height='auto';busy=true;send.disabled=true;const wait=addMessage('assistant','Thinking…','typing');
  try{const response=await fetch(`${API_BASE}/api/chat`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:history,web:useWeb})});const data=await response.json();wait.remove();if(!response.ok)throw Error(data.error||'Something went wrong');addMessage('assistant',data.reply);history.push({role:'assistant',content:data.reply})}
  catch(e){wait.remove();addMessage('assistant',e.message,'error');history.pop()}
  finally{busy=false;send.disabled=false;input.focus();check()}
}
form.addEventListener('submit',e=>{e.preventDefault();submit(input.value)});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,180)+'px'});
document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>submit(b.textContent));
document.querySelector('#newchat').onclick=()=>{history=[];messagesEl.innerHTML='';location.reload()};
document.querySelector('#clear').onclick=()=>{history=[];location.reload()};
document.querySelector('#webtoggle').onclick=e=>{e.preventDefault();useWeb=!useWeb;e.target.textContent=useWeb?'Web lookup on · click to turn off':'Use web lookup'};
