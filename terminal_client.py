"""Terminal client for a FreeAI model server running on a VPS."""
import json, urllib.parse, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SETTINGS=ROOT/'data'/'server-url.txt'

def request_json(url,payload=None):
    data=json.dumps(payload).encode() if payload is not None else None
    req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'} if data else {'User-Agent':'FreeAI-terminal/1.0'})
    with urllib.request.urlopen(req,timeout=60) as response:return json.loads(response.read().decode())

def wiki(query):
    params=urllib.parse.urlencode({'action':'opensearch','search':query,'limit':1,'namespace':0,'format':'json'})
    result=request_json('https://en.wikipedia.org/w/api.php?'+params)
    if not result[1]:raise ValueError('No Wikipedia match found.')
    title=result[1][0]
    summary=request_json('https://en.wikipedia.org/api/rest_v1/page/summary/'+urllib.parse.quote(title,safe=''))
    return {'title':title,'text':summary.get('extract','')[:2500],'source':summary.get('content_urls',{}).get('desktop',{}).get('page','')}

def server_url():
    saved=SETTINGS.read_text(encoding='utf8').strip() if SETTINGS.exists() else ''
    if not saved:
        saved=input('FreeAI server HTTPS URL (example: https://ai.example.com): ').strip().rstrip('/')
        if not saved.startswith('https://'):raise ValueError('Use an HTTPS server URL for the remote AI.')
        SETTINGS.parent.mkdir(exist_ok=True);SETTINGS.write_text(saved,encoding='utf8')
    return saved

def main():
    try: base=server_url()
    except Exception as e: print(e);return
    print('Asteria remote terminal · /learn topic · /web question · /server · /exit')
    history=[]
    while True:
        try:text=input('\nYou: ').strip()
        except (EOFError,KeyboardInterrupt):print('\nBye!');break
        if text.lower() in ('/exit','/quit'):print('Bye!');break
        if not text:continue
        try:
            if text.lower()=='/server':
                new=input('New HTTPS server URL: ').strip().rstrip('/')
                if not new.startswith('https://'):raise ValueError('Use HTTPS.')
                SETTINGS.write_text(new,encoding='utf8');base=new;print('Server address saved.');continue
            if text.lower().startswith('/learn '):
                article=wiki(text[7:].strip());result=request_json(base+'/api/learn',article);print('\nAsteria: '+result.get('reply','Saved.'));continue
            context=''
            if text.lower().startswith('/web '):
                article=wiki(text[5:].strip());context=f"{article['title']}: {article['text']} Source: {article['source']}";text=text[5:].strip()
            history.append({'role':'user','content':text})
            result=request_json(base+'/api/chat',{'messages':history[-8:],'context':context})
            reply=result.get('reply',result.get('error','No reply.'));print('\nAsteria: '+reply);history.append({'role':'assistant','content':reply})
        except Exception as e:print('\nAsteria:',e)

if __name__=='__main__':main()
