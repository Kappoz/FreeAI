from __future__ import annotations
import json, os, re, sys, threading, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE = ROOT / 'site'
DATA = ROOT / 'data'
PAGES_ORIGIN = 'https://kappoz.github.io'
import scratch_ai
LEARN_LOCK = threading.Lock()
LEARNING = False
SERVER = None
CONTROL_TOKEN = os.getenv('ASTERIA_CONTROL_TOKEN', '')

def request_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data else {'User-Agent': 'FreeAI/1.0 (local personal assistant)'}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())

def notes_read():
    DATA.mkdir(exist_ok=True)
    path = DATA / 'notes.txt'
    return path.read_text(encoding='utf8') if path.exists() else ''

def web_lookup(query):
    params = urllib.parse.urlencode({'action':'opensearch','search':query,'limit':1,'namespace':0,'format':'json'})
    result = request_json('https://en.wikipedia.org/w/api.php?' + params, timeout=12)
    if len(result) < 4 or not result[1]:
        return 'No Wikipedia result found. Try a shorter search phrase.'
    title = result[1][0]
    summary = request_json('https://en.wikipedia.org/api/rest_v1/page/summary/' + urllib.parse.quote(title, safe=''), timeout=12)
    excerpt = summary.get('extract', '')[:3500]
    link = summary.get('content_urls', {}).get('desktop', {}).get('page', '')
    return f"Wikipedia: {title}\n{excerpt}\nSource: {link}"

def learn_from_web(query):
    params=urllib.parse.urlencode({'action':'opensearch','search':query,'limit':1,'namespace':0,'format':'json'})
    result=request_json('https://en.wikipedia.org/w/api.php?'+params,timeout=12)
    if len(result)<4 or not result[1]: raise ValueError('No Wikipedia result found. Try a shorter topic.')
    title=result[1][0]
    summary=request_json('https://en.wikipedia.org/api/rest_v1/page/summary/'+urllib.parse.quote(title,safe=''),timeout=12)
    excerpt=summary.get('extract','')
    if not excerpt: raise ValueError('That page did not have readable text.')
    source=summary.get('content_urls',{}).get('desktop',{}).get('page','')
    added=scratch_ai.append_training_text(f'Question: What is {title}?\nAnswer: {excerpt}\nSource: {source}')
    def train_update():
        global LEARNING
        try: scratch_ai.train(steps=300,callback=lambda msg: print('[learn] '+msg))
        except Exception as e: print('[learn] Training needs setup:',e)
        finally: LEARNING=False
    global LEARNING
    if not LEARNING:
        LEARNING=True
        threading.Thread(target=train_update,daemon=True).start()
    return f'Added “{title}” to your local training collection ({added:,} characters). Training is starting in the background. Source: {source}'

def is_coding_request(text):
    text=text.lower()
    coding_terms=r'\b(code|coding|program|programming|script|function|method|class|algorithm|debug|bug|syntax|compile|python|javascript|typescript|java|rust|golang|sql|html|css|api|terminal|cli|compiler|variable|loop|software)\b|c\+\+|c#|\bprint\s+(?:stat(?:e)?ment|function|command)\b|\bprint\s*\('
    if re.search(coding_terms,text): return True
    return bool(re.search(r'\b(make|write|build|create|generate|fix|implement)\b.{0,60}\b(app|website|webpage|game|bot|program|script|function|class|code)\b|\bcode\s+me\b',text))

def answer(messages, use_web=False, device='cpu', model_id='asteria-1-pleiades', max_chars=None):
    if not messages: raise ValueError('Write a message first.')
    user_text = messages[-1]['content'].strip()
    if not user_text: raise ValueError('Write a message first.')
    if user_text.lower().startswith('/remember '):
        note = user_text[10:].strip()
        if not note: raise ValueError('Add the note after /remember.')
        DATA.mkdir(exist_ok=True)
        with (DATA / 'notes.txt').open('a', encoding='utf8') as f: f.write(note.replace('\n', ' ') + '\n')
        return 'Saved to your private local notes. I can use it as context in future chats.'
    if user_text.lower() == '/forget':
        (DATA / 'notes.txt').unlink(missing_ok=True)
        return 'Your saved local notes have been cleared.'
    if user_text.lower().startswith('/learn '):
        topic=user_text[7:].strip()
        if not topic: raise ValueError('Add a topic after /learn.')
        try: return learn_from_web(topic)
        except Exception as e: raise ValueError(f'Could not collect that page: {e}')
    if user_text.lower().startswith('/web '):
        use_web, user_text = True, user_text[5:].strip()
        messages = messages[:-1] + [{'role':'user','content':user_text}]
    if not user_text: raise ValueError('Add a question after /web.')
    context = ''
    if use_web:
        try: context = '\n\nWeb excerpt (Wikipedia; cite the included link if useful):\n' + web_lookup(user_text)
        except Exception as e: context = f'\n\nWeb lookup failed ({type(e).__name__}). Tell the user the lookup did not work and answer from existing knowledge only.'
    notes = notes_read().strip()
    if 'Wikipedia:' in context: context=context.split('Wikipedia:',1)[1]
    context_text=' '.join(context.split('Source:',1)[0].split())
    notes_text=' '.join(notes.split())
    context_text=(context_text+' '+notes_text).strip()
    # The current model sees only 128 characters. Keep the user's question
    # intact in that window instead of letting long system/history text hide it.
    question_prefix='Question: '
    answer_suffix='\nAnswer:'
    if context_text:
        context_prefix='\nContext: '
        context_budget=min(len(context_text),40)
        question_budget=max(1,128-len(question_prefix)-len(answer_suffix)-len(context_prefix)-context_budget)
        prompt=question_prefix+user_text[:question_budget]+context_prefix+context_text[:context_budget]+answer_suffix
    else:
        question_budget=min(len(user_text),88)
        history='\n'.join(('Question: ' if m.get('role')=='user' else 'Answer: ')+m.get('content','') for m in messages[-5:-1] if m.get('role') in ('user','assistant'))
        history_budget=max(0,128-len(question_prefix)-len(answer_suffix)-question_budget-1)
        history=history[-history_budget:] if history_budget else ''
        prompt=(history+'\n' if history else '')+question_prefix+user_text[:question_budget]+answer_suffix
    allow_code=is_coding_request(user_text)
    if allow_code:
        prompt=scratch_ai.coding_prompt(user_text,scratch_ai.retrieve_code_example(user_text),128)
    reply=scratch_ai.generate(prompt,max_chars=max_chars,device=device,model_id=model_id,allow_code=allow_code)
    for marker in ('\nQuestion:','\nSource:'):
        reply=reply.split(marker,1)[0]
    return reply.strip() or 'The model is still learning. Add more text with /learn topic and let training finish, then try again.'

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): print('[web] ' + fmt % args)
    def end_headers(self):
        if self.headers.get('Origin') == PAGES_ORIGIN:
            self.send_header('Access-Control-Allow-Origin',PAGES_ORIGIN)
            self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers','Content-Type')
            self.send_header('Access-Control-Allow-Private-Network','true')
            self.send_header('Vary','Origin')
        super().end_headers()
    def send(self, code, body, mime='application/json; charset=utf-8'):
        if isinstance(body,(dict,list)): body=json.dumps(body).encode('utf8')
        elif isinstance(body,str): body=body.encode('utf8')
        self.send_response(code); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(body)))
        self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == '/api/status':
            try:
                ready=scratch_ai.CHECKPOINT.exists()
                chars=len(scratch_ai.CORPUS.read_text(encoding='utf8')) if scratch_ai.CORPUS.exists() else 0
                self.send(200,{'ok':True,'model':scratch_ai.current_model_name(),'modelId':'asteria-1-pleiades','models':scratch_ai.available_models(),'ready':ready,'training':LEARNING,'characters':chars})
            except Exception: self.send(200,{'ok':True,'model':'Asteria scratch GPT','modelId':'asteria-1-pleiades','models':scratch_ai.available_models(),'ready':False,'training':False,'characters':0})
            return
        path='/index.html' if self.path=='/' else self.path
        files={'/index.html':('index.html','text/html; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/asteria-icon.png':('asteria-icon.png','image/png')}
        if path not in files: self.send(404,'Not found','text/plain; charset=utf-8'); return
        name,mime=files[path]; self.send(200,(SITE/name).read_bytes(),mime)
    def do_OPTIONS(self):
        if self.headers.get('Origin') != PAGES_ORIGIN:
            self.send(403,{'error':'Origin is not allowed'}); return
        self.send_response(204); self.end_headers()
    def do_POST(self):
        if self.path=='/api/shutdown':
            if not CONTROL_TOKEN or self.client_address[0] not in ('127.0.0.1','::1') or self.headers.get('X-Asteria-Token')!=CONTROL_TOKEN:
                self.send(403,{'error':'Local service control is not authorized'}); return
            self.send(200,{'ok':True,'message':'Asteria is stopping'})
            threading.Thread(target=SERVER.shutdown,daemon=True).start()
            return
        if self.path!='/api/chat': self.send(404,{'error':'Not found'}); return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size>100_000: raise ValueError('Message is too large.')
            payload=json.loads(self.rfile.read(size))
            model_id=payload.get('model','asteria-1-pleiades')
            self.send(200,{'reply':answer(payload.get('messages',[]),bool(payload.get('web',False)),device=scratch_ai.best_device(),model_id=model_id),'model':next((m['name'] for m in scratch_ai.MODEL_VERSIONS if m['id']==model_id),'')})
        except Exception as e:
            msg=str(e) if isinstance(e,(ValueError,KeyError,RuntimeError)) else 'The local model could not answer. Check the training setup and try again.'
            self.send(503,{'error':msg})

def web():
    host,port=os.getenv('HOST','127.0.0.1'),int(os.getenv('PORT','8000'))
    server=ThreadingHTTPServer((host,port),Handler)
    global SERVER
    SERVER=server
    print(f'Asteria is ready at http://{host}:{port}  (Ctrl+C to stop)')
    try: server.serve_forever()
    except KeyboardInterrupt: print('\nAsteria stopped.')
    finally: server.server_close()

def cli():
    history=[]
    model_id='asteria-1-pleiades'
    device=scratch_ai.best_device()
    supports_color=sys.stdout.isatty() and 'NO_COLOR' not in os.environ
    def paint(text,code): return f'\033[{code}m{text}\033[0m' if supports_color else text
    def model_name():
        return next((m['name'] for m in scratch_ai.MODEL_VERSIONS if m['id']==model_id),model_id)
    def show_help():
        print('  /model [number] Switch between available Asteria models')
        print('  /clear         Start a fresh conversation')
        print('  /web question  Look up a topic on Wikipedia, then ask about it')
        print('  /learn topic   Add a Wikipedia summary to local training data')
        print('  /remember note Save a private note · /forget clears notes')
        print('  /help          Show these commands · /exit quits')
    print(paint('ASTERIA TERMINAL','95;1'))
    print(f'{model_name()} · local {device.upper()} inference · longer replies than the website')
    print('Type /help for commands. This is the same trained model; GPU affects speed, not intelligence.\n')
    while True:
        try: text=input(paint('You › ','96;1')).strip()
        except (EOFError,KeyboardInterrupt): print('\nAsteria closed.'); break
        if text.lower() in ('/exit','/quit'): print('Asteria closed.'); break
        if not text: continue
        command=text.lower()
        if command in ('/help','/?'):
            show_help(); continue
        if command=='/clear':
            history.clear(); print('Conversation cleared.'); continue
        if command.startswith('/model'):
            choice=command.partition(' ')[2].strip()
            models=scratch_ai.available_models()
            if not choice:
                print('Available models: '+', '.join(f'{i}={m["name"]}' for i,m in enumerate(models)))
                print('Current model: '+model_name())
            else:
                selected=next((m for m in models if m['id']==choice or m['name'].lower()==choice),None)
                if choice.isdigit() and int(choice)<len(models): selected=models[int(choice)]
                if selected:
                    model_id=selected['id']; print('Switched to '+model_name())
                else: print('Use /model with no number to list available models.')
            continue
        history.append({'role':'user','content':text})
        try:
            reply=answer(history,command.startswith('/web '),device=device,model_id=model_id)
            print('\n'+paint(model_name()+' › ','95;1')+reply+'\n')
            history.append({'role':'assistant','content':reply})
        except Exception as e:
            print('\n'+paint('Asteria › ','91;1')+(str(e) if isinstance(e,(ValueError,RuntimeError)) else 'The local model could not answer.')+'\n')

if __name__=='__main__':
    cmd=sys.argv[1] if len(sys.argv)>1 else 'web'
    if cmd=='web': web()
    elif cmd=='chat': cli()
    elif cmd=='train': scratch_ai.train()
    elif cmd=='train-forever': scratch_ai.train_forever()
    elif cmd=='train-faculae':
        scratch_ai.train_forever(
            checkpoint_path=scratch_ai.FACULAE_CHECKPOINT,
            model_config=scratch_ai.FACULAE_CONFIG,
            weights_path=scratch_ai.ROOT/'api'/'models'/'asteria-1-1-faculae.bin',
            public_benchmark_path=scratch_ai.ROOT/'site'/'benchmark-faculae.json',
            qwen_feedback_every=20000,
        )
    elif cmd=='export': print('Exported server weights to',scratch_ai.export_vps())
    elif cmd=='finetune': scratch_ai.fine_tune_instructions()
    elif cmd=='export-instruct': print('Exported instruction candidate to',scratch_ai.export_instruction_candidate())
    else: print('Usage: python app.py [train|train-forever|train-faculae|finetune|export|export-instruct|web|chat]')
