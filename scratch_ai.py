"""A tiny decoder-only language model trained from random initialization."""
from __future__ import annotations
import gzip, io, json, math, random, re, shutil, string, struct, subprocess, urllib.request
from datetime import datetime, timezone
import os, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
CORPUS=DATA/'training.txt'
CHECKPOINT=Path(os.getenv('FREEAI_CHECKPOINT', str(DATA/'freeai-model.pt')))
INSTRUCT_CHECKPOINT=DATA/'asteria-1-instruct.pt'
_INFERENCE_CACHE={}
WIKITEXT_URL='https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet'
WIKITEXT103_URLS=(
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e/wikitext-103-raw-v1/train-00000-of-00002.parquet',
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e/wikitext-103-raw-v1/train-00001-of-00002.parquet',
)
CODING_MARKER='\n\n=== ASTERIA CODING DATASETS v2 ===\n'
LEGACY_CODING_MARKER='\n\n=== ASTERIA CODING BASICS DATASET v1 ===\n'
EXTERNAL_CODING_MARKER='\n\n=== FILTERED CODE-TRAINING-IL EXAMPLES v1 ===\n'
MULTILANG_MARKER='\n\n=== MULTI-LANGUAGE CODING DATASET v1 ===\n'
IDENTITY_MARKER='\n\n=== ASTERIA IDENTITY (OWNER-PROVIDED) v1 ===\n'
CONVERSATION_STYLE_MARKER='\n\n=== ASTERIA CONVERSATIONAL STYLE (OWNER-PROVIDED) v1 ===\n'
DOLLY_MARKER='\n\n=== GENERAL TEXT DATASET: DOLLY 15K v1 ===\n'
OASST_MARKER='\n\n=== GENERAL TEXT DATASET: OPENASSISTANT OASST1 v1 ===\n'
DOLLY_LONG_MARKER='\n\n=== LONG GENERAL TEXT DATASET: DOLLY 15K v1 ===\n'
OASST_LONG_MARKER='\n\n=== LONG GENERAL TEXT DATASET: OPENASSISTANT OASST1 v1 ===\n'
WIKITEXT103_MARKER='\n\n=== LONG GENERAL TEXT DATASET: WIKITEXT-103 v1 ===\n'
PG19_MARKER='\n\n=== LONG GENERAL TEXT DATASET: PG-19 BOOK SAMPLE v1 ===\n'
QWEN_TEACHER_MARKER='\n\n=== LOCAL QWEN TEACHER CORRECTIONS v2 ===\n'
LEGACY_QWEN_TEACHER_MARKER='\n\n=== LOCAL TEACHER DATASET: QWEN3-0.6B v1 ===\n'
INSTRUCT_DATA_URL='https://huggingface.co/datasets/BrainboxAI/code-training-il/resolve/0a3d26cb06ff546557ebfb5f2b8edb682f18d4e2/training.jsonl'
INSTRUCT_RAW=DATA/'code-training-il.jsonl'
INSTRUCT_TEXT=DATA/'code-training-il-filtered.txt'
MULTILANG_DATA_URL='https://huggingface.co/datasets/TGPRO32/Paragon-coding/resolve/3a38682/code_dataset_large.jsonl'
MULTILANG_RAW=DATA/'paragon-code.jsonl'
MULTILANG_TEXT=DATA/'paragon-code-instructions.txt'
DOLLY_DATA_URL='https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl'
DOLLY_RAW=DATA/'dolly-15k.jsonl'
DOLLY_TEXT=DATA/'dolly-15k-filtered.txt'
OASST_DATA_URL='https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/2023-04-12_oasst_ready.messages.jsonl.gz'
OASST_RAW=DATA/'oasst1-ready.messages.jsonl.gz'
OASST_TEXT=DATA/'oasst1-filtered.txt'
DOLLY_RAW_LONG_TEXT=DATA/'dolly-15k-long-filtered.txt'
OASST_RAW_LONG_TEXT=DATA/'oasst1-long-filtered.txt'
WIKITEXT103_FILES=(DATA/'wikitext-103-train-00000.parquet',DATA/'wikitext-103-train-00001.parquet')
WIKITEXT103_TEXT=DATA/'wikitext-103-sampled.txt'
IDENTITY_DATASET=ROOT/'datasets'/'asteria_identity.txt'
CONVERSATION_STYLE_DATASET=ROOT/'datasets'/'asteria_conversation_style.txt'
PG19_TEXT=DATA/'pg19-selected-books.txt'
PG19_REVISION='217f9837c7bc0f95e57984ffbfead40939abc451'
PG19_ROWS=(100,500,5000,7000,9000,11000,13000)
QWEN_TEACHER_TEXT=DATA/'qwen3-teacher-approved.txt'
CODE_EXAMPLES_FILE=ROOT/'api'/'coding-examples.tsv'
MODEL_CONFIG={'n_embd':128,'n_head':4,'n_layer':4}
FACULAE_CONFIG={'n_embd':144,'n_head':4,'n_layer':32}
FACULAE_PREVIOUS_CONFIGS=({'n_embd':144,'n_head':4,'n_layer':4},
                          {'n_embd':144,'n_head':4,'n_layer':8})
FACULAE_CHECKPOINT=DATA/'asteria-1-1-faculae.pt'
LEGACY_MODEL_CONFIG={'n_embd':64,'n_head':4,'n_layer':2}
MAX_GENERATION_CHARS=2048
ANSWER_END_MARKER='\nENDOFANSWER'
MODEL_VERSIONS=[{'id':'asteria-0','name':'Asteria 0'},{'id':'asteria-1-pleiades','name':'Asteria 1-Pleiades'},
                {'id':'asteria-1-1-faculae','name':'Asteria 1.1-Faculae'},
                {'id':'asteria-1-instruct','name':'Asteria 1-Pleiades Instruct'}]
LEGACY_MODEL_FILE=ROOT/'api'/'models'/'asteria-0.bin'
SEED_TEXT=("""Asteria is a small language model built and trained by its owner. It learns patterns from the text in its training collection. It does not know facts unless they appear in its training text. A small model can make mistakes, repeat phrases, or produce incomplete sentences. Ask clear questions and check important information.

Question: What is Asteria?
Answer: Asteria is a small language model. Its owner can add training text and train it again.

Question: Does Asteria use paid tokens?
Answer: No. It runs on the owner's computer. It can use electricity and storage, but it has no per-message API bill.

Question: How does a computer learn from examples?
Answer: A neural network adjusts many numerical weights to predict patterns in its training examples. Training compares predictions with the next character and gradually reduces the error.

Question: What is a neural network?
Answer: A neural network is a computer program with adjustable numbers arranged in layers. Training changes those numbers so the program gets better at a chosen task.

Question: What is a transformer?
Answer: A transformer is a neural network architecture that uses attention to relate different parts of a sequence. Language models use it to predict what text might come next.

Question: What is a training dataset?
Answer: A training dataset is a collection of examples used to adjust a model's weights. The examples influence what the model can learn and what it may repeat.

Question: Can a small model be as smart as ChatGPT?
Answer: A small model trained on one computer has far less data and computing power than large commercial models. It is an experiment, not an equal replacement.

Question: How can I teach Asteria a topic?
Answer: Add accurate text about the topic to the training collection, then train the model again. A few pages teach very little, so responses may still be unreliable.

Question: What should I do with an incorrect answer?
Answer: Check a reliable source. Add accurate examples to the training collection and train again, but remember that retraining does not guarantee a correct answer.

Question: What does private local AI mean?
Answer: The model runs on this computer and chat text is processed here. A web lookup sends the search request to Wikipedia when the user asks for one.

Question: Is the model already trained on the whole internet?
Answer: No. This model starts with random weights and only learns from the text its owner collects and trains on.
""")

def torch_modules():
    try: import torch, torch.nn as nn, torch.nn.functional as F
    except ImportError as e: raise RuntimeError('PyTorch is not installed yet. Run: pip install -r requirements.txt') from e
    return torch,nn,F

def model_class(n_embd=128,n_head=4,n_layer=4):
    torch,nn,F=torch_modules()
    class Block(nn.Module):
        def __init__(self,n_embd,n_head,dropout):
            super().__init__(); self.n1=nn.LayerNorm(n_embd); self.attn=nn.MultiheadAttention(n_embd,n_head,dropout=dropout,batch_first=True); self.n2=nn.LayerNorm(n_embd)
            self.ff=nn.Sequential(nn.Linear(n_embd,4*n_embd),nn.GELU(),nn.Linear(4*n_embd,n_embd),nn.Dropout(dropout))
        def forward(self,x):
            z=self.n1(x); length=z.size(1); mask=torch.triu(torch.ones(length,length,device=z.device,dtype=torch.bool),diagonal=1)
            x=x+self.attn(z,z,z,attn_mask=mask,need_weights=False)[0]; return x+self.ff(self.n2(x))
    class TinyGPT(nn.Module):
        def __init__(self,vocab_size,block_size=128):
            super().__init__(); self.block_size=block_size; self.token=nn.Embedding(vocab_size,n_embd); self.position=nn.Embedding(block_size,n_embd)
            self.blocks=nn.Sequential(*[Block(n_embd,n_head,.1) for _ in range(n_layer)]); self.norm=nn.LayerNorm(n_embd); self.head=nn.Linear(n_embd,vocab_size,bias=False); self.head.weight=self.token.weight
        def forward(self,idx):
            _,length=idx.shape; x=self.token(idx)+self.position(torch.arange(length,device=idx.device)); return self.head(self.norm(self.blocks(x)))
    return TinyGPT

def model_name(config):
    if config==MODEL_CONFIG: return 'Asteria 1-Pleiades'
    if config==FACULAE_CONFIG: return 'Asteria 1.1-Faculae (~8.06M parameters)'
    if config in FACULAE_PREVIOUS_CONFIGS: return 'Asteria 1.1-Faculae (pre-upgrade checkpoint)'
    if config==LEGACY_MODEL_CONFIG: return 'Asteria 0'
    return 'Asteria scratch GPT'

def training_batch_size(torch, config, device):
    """Use smaller batches for deeper models and when CUDA memory is occupied."""
    layers=int(config.get('n_layer',4))
    if device!='cuda': return 2 if layers>=24 else 4 if layers>=8 else 8
    batch=32 if layers<8 else 16 if layers<24 else 8
    try:
        free_bytes,_=torch.cuda.mem_get_info()
        if free_bytes<8*1024**3: batch=min(batch,8)
        if free_bytes<4*1024**3: batch=min(batch,4)
        if free_bytes<2*1024**3: batch=1
    except (RuntimeError,AttributeError):
        batch=min(batch,4) if layers>=24 else batch
    return batch

def current_model_name():
    if not CHECKPOINT.exists(): return 'Asteria scratch GPT'
    saved=torch_modules()[0].load(CHECKPOINT,map_location='cpu',weights_only=False)
    return model_name(saved.get('model_config',{'n_embd':64,'n_head':4,'n_layer':2}))

def archive_checkpoint(path, step):
    archive=DATA/f'asteria-previous-checkpoint-{int(step)}.pt'
    if archive.exists():
        archive=DATA/f'asteria-previous-checkpoint-{int(step)}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.pt'
    shutil.copy2(path,archive)
    return archive

def available_models():
    return [model for model in MODEL_VERSIONS
            if (model['id']!='asteria-1-instruct' or INSTRUCT_CHECKPOINT.exists() or (ROOT/'api'/'models'/'asteria-1-instruct.bin').exists())
            and (model['id']!='asteria-1-1-faculae' or FACULAE_CHECKPOINT.exists() or (ROOT/'api'/'models'/'asteria-1-1-faculae.bin').exists())]

def model_checkpoint(model_id='asteria-1-pleiades'):
    if model_id=='asteria-1-pleiades':
        output=CHECKPOINT; source=ROOT/'api'/'model.bin'
    elif model_id=='asteria-1-1-faculae':
        output=FACULAE_CHECKPOINT; source=ROOT/'api'/'models'/'asteria-1-1-faculae.bin'
    elif model_id=='asteria-1-instruct':
        output=INSTRUCT_CHECKPOINT; source=ROOT/'api'/'models'/'asteria-1-instruct.bin'
    elif model_id=='asteria-0':
        output=DATA/'asteria-0.pt'; source=LEGACY_MODEL_FILE
    else: raise ValueError('Choose an available Asteria model.')
    if not output.exists() and source.exists(): import_binary_checkpoint(source,output)
    return output

def import_binary_checkpoint(source,output):
    """Convert a bundled Vercel weights file into a local PyTorch checkpoint."""
    import numpy as np
    torch,_,_=torch_modules(); raw=source.read_bytes()
    magic,vocab_size,block_size,dim,heads,layers,version=struct.unpack_from('<8s6I',raw)
    if magic!=b'FREAI001' or version!=1 or not vocab_size or not block_size or not dim or not heads or layers>64:
        raise RuntimeError('The published Asteria weights have an unsupported format.')
    offset=struct.calcsize('<8s6I'); vocab=[chr(value) for value in raw[offset:offset+vocab_size]]; offset+=vocab_size
    state={}
    def take(name,shape):
        nonlocal offset
        count=math.prod(shape); array=np.frombuffer(raw,dtype='<f4',count=count,offset=offset).copy().reshape(shape)
        offset+=count*4; state[name]=torch.from_numpy(array)
    take('token.weight',(vocab_size,dim)); take('position.weight',(block_size,dim))
    for layer in range(layers):
        prefix=f'blocks.{layer}.'
        for key,shape in (
            ('n1.weight',(dim,)),('n1.bias',(dim,)),('attn.in_proj_weight',(3*dim,dim)),('attn.in_proj_bias',(3*dim,)),
            ('attn.out_proj.weight',(dim,dim)),('attn.out_proj.bias',(dim,)),('n2.weight',(dim,)),('n2.bias',(dim,)),
            ('ff.0.weight',(4*dim,dim)),('ff.0.bias',(4*dim,)),('ff.2.weight',(dim,4*dim)),('ff.2.bias',(dim,))): take(prefix+key,shape)
    take('norm.weight',(dim,)); take('norm.bias',(dim,)); state['head.weight']=state['token.weight'].clone()
    if offset!=len(raw): raise RuntimeError('The archived Asteria 0 weights are incomplete.')
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state':state,'vocab':vocab,'block_size':block_size,'steps':0,'trained_chars':0,
                'model_config':{'n_embd':dim,'n_head':heads,'n_layer':layers}},output)
    return output

def clean_text(text):
    keep=set(string.printable)
    return ''.join(char if char in keep else ' ' for char in text)

def download_starter_corpus():
    print('Downloading the free WikiText-2 starter corpus (about 7 MB)...',flush=True)
    request=urllib.request.Request(WIKITEXT_URL,headers={'User-Agent':'FreeAI/1.0 (educational local model)'})
    with urllib.request.urlopen(request,timeout=120) as response: archive=response.read()
    try:
        import pyarrow.parquet as parquet
    except ImportError as e:
        raise RuntimeError('Install the corpus reader first: pip install -r requirements.txt') from e
    table=parquet.read_table(io.BytesIO(archive),columns=['text'])
    text='\n'.join(value for value in table.column('text').to_pylist() if value)
    CORPUS.write_text(SEED_TEXT+'\n\n'+clean_text(text),encoding='utf8')
    print(f'Loaded {len(text):,} characters from the CC BY-SA WikiText-2 corpus.',flush=True)

def include_coding_dataset():
    """Add general reading/conversation data and coding examples once."""
    if not CORPUS.exists(): download_starter_corpus()
    include_general_datasets()
    existing=CORPUS.read_text(encoding='utf8')
    if CODING_MARKER not in existing:
        files=sorted((ROOT/'datasets').glob('coding_*.txt'))
        if LEGACY_CODING_MARKER in existing:
            files=[path for path in files if path.name!='coding_basics.txt']
        if not files: raise RuntimeError(f'No coding dataset files found in {ROOT / "datasets"}')
        coding='\n\n'.join(f'Dataset pack: {path.stem}\n'+path.read_text(encoding='utf8') for path in files)
        coding=clean_text(coding)
        with CORPUS.open('a',encoding='utf8') as f: f.write(CODING_MARKER+coding+'\n')
        print(f'Added {len(files)} original coding dataset packs ({len(coding):,} characters) to the local training corpus.',flush=True)
        existing=CORPUS.read_text(encoding='utf8')
    if EXTERNAL_CODING_MARKER not in existing:
        coding,examples=prepare_instruction_dataset()
        with CORPUS.open('a',encoding='utf8') as f: f.write(EXTERNAL_CODING_MARKER+coding+'\n')
        print(f'Added {examples:,} short Python/TypeScript instruction examples ({len(coding):,} characters).',flush=True)
        existing=CORPUS.read_text(encoding='utf8')
    if MULTILANG_MARKER not in existing:
        coding,examples=prepare_multilanguage_dataset()
        with CORPUS.open('a',encoding='utf8') as f: f.write(MULTILANG_MARKER+coding+'\n')
        print(f'Added {examples:,} balanced multi-language coding examples ({len(coding):,} characters).',flush=True)

def export_code_examples():
    """Create a compact inference-time reference index from the original coding packs."""
    examples=[]; seen=set()
    for path in sorted((ROOT/'datasets').glob('coding_*.txt')):
        text=path.read_text(encoding='utf8')
        for match in re.finditer(r'Question:\s*(.*?)\nAnswer:\s*(.*?)(?=\nQuestion:\s*|\Z)',text,re.S):
            question=' '.join(match.group(1).split())
            answer=' '.join(match.group(2).split())
            if not question or not answer or '\t' in question or '\t' in answer: continue
            key=(question,answer)
            if key not in seen: seen.add(key); examples.append(key)
    if not examples: raise RuntimeError('No coding examples were found for coding mode.')
    CODE_EXAMPLES_FILE.parent.mkdir(parents=True,exist_ok=True)
    CODE_EXAMPLES_FILE.write_text(''.join(question+'\t'+answer+'\n' for question,answer in examples),encoding='utf8')

_CODE_EXAMPLES=None
_CODE_STOP_WORDS={'a','an','and','are','as','at','be','build','can','code','create','do','for','from','function','give','help','how','i','implement','in','into','make','me','of','on','or','please','program','show','the','to','use','using','write'}

def retrieve_code_example(question):
    """Return the closest original coding example by shared meaningful words."""
    global _CODE_EXAMPLES
    if _CODE_EXAMPLES is None:
        if not CODE_EXAMPLES_FILE.exists(): export_code_examples()
        examples=[]
        for line in CODE_EXAMPLES_FILE.read_text(encoding='utf8').splitlines():
            if '\t' in line:
                sample_question,answer=line.split('\t',1)
                examples.append((sample_question,answer))
        _CODE_EXAMPLES=examples
    def words(value):
        return {word for word in re.findall(r'[a-z0-9+#.]+',value.lower()) if len(word)>1 and word not in _CODE_STOP_WORDS}
    query_words=words(question)
    if not query_words: return _CODE_EXAMPLES[0] if _CODE_EXAMPLES else None
    best=None; best_score=0
    for example in _CODE_EXAMPLES:
        overlap=len(query_words & words(example[0]))
        score=overlap/(len(query_words)+1)
        if score>best_score: best,best_score=example,score
    return best or (_CODE_EXAMPLES[0] if _CODE_EXAMPLES else None)

def coding_prompt(question,example,block_size=128):
    """Place a retrieved coding example before the requested task in the model context."""
    if not example: return 'Question: '+question[-max(1,block_size-18):]+'\nAnswer:'
    question_prefix='Question: '; answer_prefix='\nAnswer: '; next_question='\nQuestion: '; suffix='\nAnswer:'
    overhead=len(question_prefix)+len(answer_prefix)+len(next_question)+len(suffix)
    available=max(0,block_size-overhead)
    sample_question,answer=example
    sample_question_budget=min(len(sample_question),min(20,available//5))
    answer_budget=min(len(answer),min(36,available//3))
    user_budget=max(1,available-sample_question_budget-answer_budget)
    prompt=question_prefix+sample_question[:sample_question_budget]+answer_prefix+answer[:answer_budget]+next_question+question[-user_budget:]+suffix
    return prompt[-block_size:]

def include_general_datasets():
    """Insert each general text source before the coding sections in the corpus."""
    existing=CORPUS.read_text(encoding='utf8')
    for marker,prepare,label in ((IDENTITY_MARKER,prepare_identity_dataset,'Asteria identity'),
                                 (CONVERSATION_STYLE_MARKER,prepare_conversation_style_dataset,'Asteria conversational style'),
                                 (DOLLY_MARKER,prepare_dolly_dataset,'Dolly 15K'),
                                 (OASST_MARKER,prepare_oasst_dataset,'OpenAssistant OASST1'),
                                 (DOLLY_LONG_MARKER,prepare_dolly_long_dataset,'long Dolly 15K'),
                                 (OASST_LONG_MARKER,prepare_oasst_long_dataset,'long OpenAssistant OASST1'),
                                 (WIKITEXT103_MARKER,prepare_wikitext103_dataset,'WikiText-103 article sample'),
                                 (PG19_MARKER,prepare_pg19_dataset,'PG-19 public-domain book sample')):
        if marker in existing: continue
        text,examples=prepare()
        coding_positions=[position for token in (LEGACY_CODING_MARKER,CODING_MARKER) if (position:=existing.find(token))>=0]
        insert_at=min(coding_positions) if coding_positions else len(existing)
        section='\n\n'+marker+clean_text(text)+'\n'
        existing=existing[:insert_at]+section+existing[insert_at:]
        temporary=CORPUS.with_suffix('.txt.tmp'); temporary.write_text(existing,encoding='utf8'); temporary.replace(CORPUS)
        print(f'Added {examples:,} {label} examples ({len(text):,} characters).',flush=True)
    if QWEN_TEACHER_TEXT.exists():
        text=clean_text(QWEN_TEACHER_TEXT.read_text(encoding='utf8')).strip()
        if text:
            old_marker=next((marker for marker in (QWEN_TEACHER_MARKER,LEGACY_QWEN_TEACHER_MARKER) if marker in existing),'')
            marker_at=existing.find(old_marker) if old_marker else -1
            if marker_at>=0:
                end_positions=[position for token in (LEGACY_CODING_MARKER,CODING_MARKER)
                               if (position:=existing.find(token,marker_at+len(old_marker)))>=0]
                end_at=min(end_positions) if end_positions else len(existing)
                updated=existing[:marker_at]+QWEN_TEACHER_MARKER+text+'\n\n'+existing[end_at:]
            else:
                coding_positions=[position for token in (LEGACY_CODING_MARKER,CODING_MARKER) if (position:=existing.find(token))>=0]
                insert_at=min(coding_positions) if coding_positions else len(existing)
                updated=existing[:insert_at]+'\n\n'+QWEN_TEACHER_MARKER+text+'\n'+existing[insert_at:]
            if updated!=existing:
                temporary=CORPUS.with_suffix('.txt.tmp'); temporary.write_text(updated,encoding='utf8'); temporary.replace(CORPUS)
            examples=sum(1 for line in text.splitlines() if line.startswith('Question: '))
            print(f'Synced {examples:,} local Qwen teacher examples ({len(text):,} characters) as a separate training source.',flush=True)

def download_dataset_file(url,path,label,minimum_size):
    DATA.mkdir(exist_ok=True)
    if path.exists(): return
    print(f'Downloading {label} (once)...',flush=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'Asteria/1.0 (open educational model training)'})
        with urllib.request.urlopen(request,timeout=300) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response,output)
        if temporary.stat().st_size<minimum_size: raise RuntimeError(f'The {label} download was unexpectedly small.')
        temporary.replace(path)
    finally: temporary.unlink(missing_ok=True)

def prepare_identity_dataset():
    """Use only the identity answer explicitly supplied by the owner."""
    text=IDENTITY_DATASET.read_text(encoding='utf8')
    return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))

def prepare_conversation_style_dataset():
    """Use owner-provided dialogue examples to teach a warm, transparent tone."""
    text=CONVERSATION_STYLE_DATASET.read_text(encoding='utf8')
    return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))

def prepare_dolly_dataset(max_chars=512):
    """Keep short general-purpose instruction/response pairs from Dolly 15K."""
    if DOLLY_TEXT.exists():
        text=DOLLY_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    download_dataset_file(DOLLY_DATA_URL,DOLLY_RAW,'Dolly 15K general Q&A dataset',1_000_000)
    chunks=[]; seen=set()
    with DOLLY_RAW.open(encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            prompt=str(row.get('instruction','')).strip(); context=str(row.get('context','')).strip(); answer=str(row.get('response','')).strip()
            if not prompt or not answer: continue
            sample=f'Question: {prompt}' + (f' Context: {context}' if context else '') + f'\nAnswer: {answer}'
            if len(sample)>max_chars or sample in seen: continue
            seen.add(sample); chunks.append(sample)
    if len(chunks)<100: raise RuntimeError('The Dolly 15K download did not contain enough short examples.')
    text=clean_text('\n\n'.join(chunks)); temporary=DOLLY_TEXT.with_suffix('.txt.tmp')
    temporary.write_text(text,encoding='utf8'); temporary.replace(DOLLY_TEXT)
    return text,len(chunks)

def prepare_oasst_dataset(max_chars=512):
    """Build short English prompt/answer pairs from OASST1 conversation trees."""
    if OASST_TEXT.exists():
        text=OASST_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    download_dataset_file(OASST_DATA_URL,OASST_RAW,'OpenAssistant OASST1 conversations',1_000_000)
    messages={}; chunks=[]; seen=set()
    with gzip.open(OASST_RAW,'rt',encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            if row.get('lang')!='en' or row.get('deleted',False): continue
            message_id=str(row.get('message_id','')); role=str(row.get('role','')).lower()
            body=str(row.get('text','')).strip()
            if not message_id or not body or len(body)>max_chars: continue
            if role in ('prompter','assistant'):
                messages[message_id]=(role,str(row.get('parent_id','')),body)
    for role,parent_id,body in messages.values():
        if role!='assistant' or parent_id not in messages: continue
        parent_role,_,prompt=messages[parent_id]
        if parent_role!='prompter': continue
        sample=f'Question: {prompt}\nAnswer: {body}'
        if len(sample)<=max_chars and sample not in seen:
            seen.add(sample); chunks.append(sample)
    if len(chunks)<100: raise RuntimeError('The OpenAssistant OASST1 download did not contain enough short English conversations.')
    text=clean_text('\n\n'.join(chunks)); temporary=OASST_TEXT.with_suffix('.txt.tmp')
    temporary.write_text(text,encoding='utf8'); temporary.replace(OASST_TEXT)
    return text,len(chunks)

def prepare_dolly_long_dataset(max_chars=4096,min_chars=768,min_answer_chars=512):
    """Keep longer human-written Dolly answers as a separate training source."""
    if DOLLY_RAW_LONG_TEXT.exists():
        text=DOLLY_RAW_LONG_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    download_dataset_file(DOLLY_DATA_URL,DOLLY_RAW,'Dolly 15K general Q&A dataset',1_000_000)
    chunks=[]; seen=set()
    with DOLLY_RAW.open(encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            prompt=str(row.get('instruction','')).strip(); context=str(row.get('context','')).strip(); answer=str(row.get('response','')).strip()
            if not prompt or len(answer)<min_answer_chars: continue
            sample=f'Question: {prompt}' + (f' Context: {context}' if context else '') + f'\nAnswer: {answer}'
            if not min_chars<len(sample)<=max_chars or sample in seen: continue
            seen.add(sample); chunks.append(sample)
    if not chunks: raise RuntimeError('No longer Dolly answers fit the requested length range.')
    text=clean_text('\n\n'.join(chunks)); temporary=DOLLY_RAW_LONG_TEXT.with_suffix('.txt.tmp')
    temporary.write_text(text,encoding='utf8'); temporary.replace(DOLLY_RAW_LONG_TEXT)
    return text,len(chunks)

def prepare_oasst_long_dataset(max_chars=4096,min_chars=768,min_answer_chars=512):
    """Keep longer English OASST1 answers as a separate training source."""
    if OASST_RAW_LONG_TEXT.exists():
        text=OASST_RAW_LONG_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    download_dataset_file(OASST_DATA_URL,OASST_RAW,'OpenAssistant OASST1 conversations',1_000_000)
    messages={}
    with gzip.open(OASST_RAW,'rt',encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            if row.get('lang')!='en' or row.get('deleted',False): continue
            message_id=str(row.get('message_id','')); role=str(row.get('role','')).lower()
            body=str(row.get('text','')).strip()
            if message_id and body and len(body)<=max_chars and role in ('prompter','assistant'):
                messages[message_id]=(role,str(row.get('parent_id','')),body)
    chunks=[]; seen=set()
    for role,parent_id,answer in messages.values():
        if role!='assistant' or len(answer)<min_answer_chars or parent_id not in messages: continue
        parent_role,_,prompt=messages[parent_id]
        if parent_role!='prompter': continue
        sample=f'Question: {prompt}\nAnswer: {answer}'
        if min_chars<len(sample)<=max_chars and sample not in seen:
            seen.add(sample); chunks.append(sample)
    if not chunks: raise RuntimeError('No longer English OASST1 answers fit the requested length range.')
    text=clean_text('\n\n'.join(chunks)); temporary=OASST_RAW_LONG_TEXT.with_suffix('.txt.tmp')
    temporary.write_text(text,encoding='utf8'); temporary.replace(OASST_RAW_LONG_TEXT)
    return text,len(chunks)

def prepare_wikitext103_dataset(sample_rate=0.015,min_chars=5_000_000):
    """Download WikiText-103, then keep a deterministic 1.5% sample to bound RAM use."""
    if WIKITEXT103_TEXT.exists():
        text=WIKITEXT103_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.strip())
    for url,path,index in zip(WIKITEXT103_URLS,WIKITEXT103_FILES,(0,1)):
        download_dataset_file(url,path,f'WikiText-103 article shard {index+1}/2 (about 157 MB)',100_000_000)
    try:
        import pyarrow.parquet as parquet
    except ImportError as e:
        raise RuntimeError('Install the corpus reader first: pip install -r requirements.txt') from e
    rng=random.Random(103); chunks=[]; characters=0
    for path in WIKITEXT103_FILES:
        parquet_file=parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=8192,columns=['text']):
            for value in batch.column(0).to_pylist():
                if value and rng.random()<sample_rate:
                    sample=clean_text(value.strip())
                    if sample:
                        chunks.append(sample); characters+=len(sample)+2
    if characters<min_chars:
        raise RuntimeError(f'The sampled WikiText-103 corpus was unexpectedly small ({characters:,} characters).')
    text='\n\n'.join(chunks); temporary=WIKITEXT103_TEXT.with_suffix('.txt.tmp')
    temporary.write_text(text,encoding='utf8'); temporary.replace(WIKITEXT103_TEXT)
    return text,len(chunks)

def prepare_pg19_dataset(min_book_chars=100_000):
    """Download a small, pinned subset of PG-19 complete books through the HF row API."""
    if PG19_TEXT.exists():
        text=PG19_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('BOOK: '))
    DATA.mkdir(exist_ok=True); books=[]; seen=set()
    for offset in PG19_ROWS:
        url=('https://datasets-server.huggingface.co/rows?dataset=fla-hub%2Fpg19&config=default'
             f'&split=train&offset={offset}&length=1&revision={PG19_REVISION}')
        request=urllib.request.Request(url,headers={'User-Agent':'Asteria/1.0 (open educational model training)'})
        with urllib.request.urlopen(request,timeout=180) as response:
            payload=json.loads(response.read().decode('utf8'))
        rows=payload.get('rows',[])
        if len(rows)!=1 or not isinstance(rows[0].get('row'),dict):
            raise RuntimeError(f'PG-19 did not return the expected book at row {offset}.')
        row=rows[0]['row']; title=str(row.get('short_book_title','')).strip()
        year=int(row.get('publication_date',0) or 0); body=str(row.get('text','')).strip()
        if not title or not (0<year<1919) or len(body)<min_book_chars: continue
        start=re.search(r'\*\*\*\s*START OF[^\n]*\*\*\*\s*',body,re.IGNORECASE)
        end=re.search(r'\*\*\*\s*END OF[^\n]*\*\*\*',body,re.IGNORECASE)
        if start: body=body[start.end():]
        if end: body=body[:end.start()]
        body=clean_text(body).strip()
        key=(title.casefold(),year)
        if len(body)<min_book_chars or key in seen: continue
        seen.add(key); books.append(f'BOOK: {title} ({year})\n{body}')
        print(f'Fetched PG-19 book {len(books)}/{len(PG19_ROWS)} · {title} · {len(body):,} characters.',flush=True)
    if len(books)<4:
        raise RuntimeError(f'PG-19 returned only {len(books)} usable long books; expected at least 4.')
    text='\n\n'.join(books)
    temporary=PG19_TEXT.with_suffix('.txt.tmp'); temporary.write_text(text,encoding='utf8'); temporary.replace(PG19_TEXT)
    return text,len(books)

def prepare_multilanguage_dataset():
    """Download and format the MIT Paragon multi-language coding set."""
    DATA.mkdir(exist_ok=True)
    if not MULTILANG_RAW.exists():
        print('Downloading the 7-language coding set (about 1.4 MB, once)...',flush=True)
        request=urllib.request.Request(MULTILANG_DATA_URL,headers={'User-Agent':'Asteria/1.0 (open coding model training)'})
        temporary=MULTILANG_RAW.with_suffix('.jsonl.tmp')
        try:
            with urllib.request.urlopen(request,timeout=120) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response,output)
            if temporary.stat().st_size<100_000: raise RuntimeError('The multi-language dataset download was unexpectedly small.')
            temporary.replace(MULTILANG_RAW)
        finally:
            temporary.unlink(missing_ok=True)
    if MULTILANG_TEXT.exists():
        text=MULTILANG_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    chunks=[]; languages=set()
    with MULTILANG_RAW.open(encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            language=str(row.get('language','')).strip()
            task=str(row.get('task_description','')).strip()
            code=str(row.get('code','')).strip()
            explanation=str(row.get('explanation','')).strip()
            if not language or not task or not code: continue
            sample=f'Question: Write a {language} solution for this task: {task}\nAnswer: {code}'
            if explanation: sample+='\nExplanation: '+explanation
            if len(sample)>768: continue
            chunks.append(sample); languages.add(language.lower())
    if len(chunks)<1000 or len(languages)<7:
        raise RuntimeError('The downloaded multi-language dataset did not have the expected examples and languages.')
    text=clean_text('\n\n'.join(chunks))
    temporary=MULTILANG_TEXT.with_suffix('.txt.tmp'); temporary.write_text(text,encoding='utf8'); temporary.replace(MULTILANG_TEXT)
    return text,len(chunks)

def split_multilanguage_section(text):
    marker_at=text.find(MULTILANG_MARKER)
    if marker_at<0: return text,''
    return text[:marker_at],text[marker_at+len(MULTILANG_MARKER):]

def prepare_instruction_dataset(max_chars=512):
    """Download the attributed public set and keep short instruction/answer pairs."""
    DATA.mkdir(exist_ok=True)
    if not INSTRUCT_RAW.exists():
        print('Downloading the coding instruction set (about 48 MB, once)...',flush=True)
        request=urllib.request.Request(INSTRUCT_DATA_URL,headers={'User-Agent':'Asteria/1.0 (open coding model training)'})
        temporary=INSTRUCT_RAW.with_suffix('.jsonl.tmp')
        try:
            with urllib.request.urlopen(request,timeout=300) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response,output)
            if temporary.stat().st_size<1_000_000: raise RuntimeError('The coding dataset download was unexpectedly small.')
            temporary.replace(INSTRUCT_RAW)
        finally:
            temporary.unlink(missing_ok=True)
    if INSTRUCT_TEXT.exists():
        text=INSTRUCT_TEXT.read_text(encoding='utf8')
        return clean_text(text),sum(1 for line in text.splitlines() if line.startswith('Question: '))
    chunks=[]; seen=set(); examples=0
    with INSTRUCT_RAW.open(encoding='utf8') as source:
        for line in source:
            try: row=json.loads(line)
            except (ValueError,TypeError): continue
            messages=row.get('messages',[])
            user=next((m.get('content','') for m in messages if m.get('role')=='user' and isinstance(m.get('content'),str)),'').strip()
            assistant=next((m.get('content','') for m in messages if m.get('role')=='assistant' and isinstance(m.get('content'),str)),'').strip()
            sample=f'Question: {user}\nAnswer: {assistant}'
            if not user or not assistant or len(sample)>max_chars or sample in seen: continue
            seen.add(sample); chunks.append(sample); examples+=1
    text=clean_text('\n\n'.join(chunks))
    temporary=INSTRUCT_TEXT.with_suffix('.txt.tmp'); temporary.write_text(text,encoding='utf8'); temporary.replace(INSTRUCT_TEXT)
    return text,examples

def split_general_sections(text):
    """Return separate text sources so small sources are not drowned out by WikiText."""
    source_markers=(IDENTITY_MARKER,CONVERSATION_STYLE_MARKER,DOLLY_MARKER,OASST_MARKER,DOLLY_LONG_MARKER,OASST_LONG_MARKER,
                    WIKITEXT103_MARKER,PG19_MARKER,LEGACY_QWEN_TEACHER_MARKER,QWEN_TEACHER_MARKER)
    found=sorted((text.find(marker),marker) for marker in source_markers if text.find(marker)>=0)
    if not found: return [text]
    sections=[]; start=0
    for position,marker in found:
        if position>start: sections.append(text[start:position])
        start=position+len(marker)
    if start<len(text): sections.append(text[start:])
    return [section for section in sections if section]

def add_answer_end_markers(text):
    """Teach Q&A records a consistent textual signal for where answers end."""
    pattern=re.compile(r'(Question:[^\n]*\nAnswer:.*?)(?=\n\nQuestion:|\Z)',re.DOTALL)
    def mark(match):
        record=match.group(1)
        if ANSWER_END_MARKER not in record[-64:]:
            record=record.rstrip()+ANSWER_END_MARKER
        return record
    return pattern.sub(mark,text)

def train(steps=4000, callback=None, model_config=None):
    torch,_,F=torch_modules(); DATA.mkdir(exist_ok=True)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    report=callback or (lambda message: print(message,flush=True))
    include_coding_dataset()
    text=clean_text(CORPUS.read_text(encoding='utf8'))
    if CORPUS.read_text(encoding='utf8') != text: CORPUS.write_text(text,encoding='utf8')
    if len(text)<800: raise RuntimeError('Add more text first. The training collection should have at least 800 characters.')
    dataset_markers=[marker for marker in (LEGACY_CODING_MARKER,CODING_MARKER) if marker in text]
    if not dataset_markers: raise RuntimeError('The coding dataset marker is missing from the training corpus.')
    marker=min(dataset_markers,key=text.index); marker_at=text.index(marker)
    general_text,coding_text=text[:marker_at],text[marker_at+len(marker):]
    general_text=add_answer_end_markers(general_text); coding_text=add_answer_end_markers(coding_text)
    vocab=sorted(set(text)|set(string.printable)); stoi={c:i for i,c in enumerate(vocab)}
    general_ids=[torch.tensor([stoi[c] for c in source],dtype=torch.long) for source in split_general_sections(general_text)]
    report(f'General-text mix includes {len(general_ids)} separately sampled sources.')
    base_code_text,multilang_text=split_multilanguage_section(coding_text)
    coding_ids=torch.tensor([stoi[c] for c in base_code_text],dtype=torch.long)
    multilang_ids=torch.tensor([stoi[c] for c in multilang_text],dtype=torch.long)
    if min(map(len,general_ids))<256 or max(len(coding_ids),len(multilang_ids))<256: raise RuntimeError('Training collection or coding dataset is too short.')
    model_config=model_config or MODEL_CONFIG.copy()
    usable_code=[len(tokens) for tokens in (coding_ids,multilang_ids) if len(tokens)>0]
    device='cuda' if torch.cuda.is_available() else 'cpu'; block_size=min(128,min(map(len,general_ids))//4,min(usable_code)//4); batch_size=training_batch_size(torch,model_config,device)
    report(f'Training mix: about 7/8 general text across {len(general_ids)} sources and 1/8 code, split evenly between existing and multi-language examples · {len(coding_text):,} coding characters')
    TinyGPT=model_class(**model_config); model=TinyGPT(len(vocab),block_size=block_size).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    report(f'Training {model_name(model_config)} · {sum(parameter.numel() for parameter in model.parameters()):,} parameters')
    def batch():
        code_count=max(1,batch_size//8); general_count=batch_size-code_count
        def sample(sources,count):
            pairs=[]
            for _ in range(count):
                source=random.choice(sources); start=int(torch.randint(0,len(source)-block_size-1,(1,)).item())
                pairs.append((source[start:start+block_size],source[start+1:start+block_size+1]))
            return [pair[0] for pair in pairs],[pair[1] for pair in pairs]
        xs,ys=sample(general_ids,general_count)
        code_x=[]; code_y=[]
        for _ in range(code_count):
            source=multilang_ids if len(multilang_ids)>block_size+1 and (not len(coding_ids) or random.random()<0.5) else coding_ids
            cx,cy=sample([source],1); code_x.extend(cx); code_y.extend(cy)
        x=torch.stack(xs+code_x).to(device); y=torch.stack(ys+code_y).to(device)
        order=torch.randperm(batch_size,device=device)
        return x[order],y[order]
    model.train()
    for step in range(steps):
        x,y=batch(); logits=model(x); loss=F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1)); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%200==0 or step==steps-1: report(f'Training {step+1}/{steps} · loss {loss.item():.3f} · {device.upper()}')
    if CHECKPOINT.exists():
        old=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
        if old.get('model_config',LEGACY_MODEL_CONFIG)!=model_config:
            archive=archive_checkpoint(CHECKPOINT,old.get('step',old.get('steps',0)))
            report(f'Archived the previous checkpoint at {archive}.')
    payload={'state':model.cpu().state_dict(),'vocab':vocab,'block_size':block_size,'trained_chars':len(text),'steps':steps,'model_config':model_config}
    torch.save(payload,CHECKPOINT)
    report(f'Training complete · saved {CHECKPOINT.name} ({len(text):,} characters of training text)')

def generate_training_answer(torch, model, vocab, block_size, prompt, device, max_chars=180):
    """Generate a short answer from the live training weights for teacher feedback."""
    model.eval()
    try:
        stoi={char:index for index,char in enumerate(vocab)}
        itos={index:char for index,char in enumerate(vocab)}
        prompt_ids=[stoi.get(char,0) for char in prompt][-block_size:]
        idx=torch.tensor([prompt_ids or [0]],dtype=torch.long,device=device)
        generated=[]
        with torch.inference_mode():
            for _ in range(max_chars):
                logits=model(idx[:,-block_size:])[:,-1,:]/0.65
                nxt=torch.multinomial(torch.softmax(logits,dim=-1),1)
                idx=torch.cat([idx,nxt],dim=1)
                generated.append(itos.get(int(nxt.item()),''))
                answer=''.join(generated)
                if any(marker in answer for marker in (ANSWER_END_MARKER,'\nQuestion:','\nSource:')):
                    break
        answer=''.join(generated)
        for marker in (ANSWER_END_MARKER,'\nQuestion:','\nSource:'):
            answer=answer.split(marker,1)[0]
        return answer.strip()
    finally:
        model.train()

def train_forever(checkpoint_every=1000, publish_every=20000, callback=None, checkpoint_path=None,
                  model_config=None, weights_path=None, public_benchmark_path=None, qwen_feedback_every=0):
    """Resume training forever; checkpoint, publish, and optionally integrate periodic Qwen corrections."""
    torch,_,F=torch_modules(); DATA.mkdir(exist_ok=True)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    report=callback or (lambda message: print(message,flush=True))
    checkpoint_path=Path(checkpoint_path) if checkpoint_path else CHECKPOINT
    model_config=(model_config or MODEL_CONFIG).copy()
    weights_path=Path(weights_path) if weights_path else ROOT/'api'/'model.bin'
    public_benchmark_path=Path(public_benchmark_path) if public_benchmark_path else ROOT/'site'/'benchmark.json'
    if not weights_path.is_absolute(): weights_path=ROOT/weights_path
    if not public_benchmark_path.is_absolute(): public_benchmark_path=ROOT/public_benchmark_path
    include_coding_dataset()
    text=clean_text(CORPUS.read_text(encoding='utf8'))
    dataset_markers=[marker for marker in (LEGACY_CODING_MARKER,CODING_MARKER) if marker in text]
    if not dataset_markers: raise RuntimeError('The coding dataset marker is missing from the training corpus.')
    marker=min(dataset_markers,key=text.index); marker_at=text.index(marker)
    general_text,coding_text=text[:marker_at],text[marker_at+len(marker):]
    teacher_marker=next((item for item in (QWEN_TEACHER_MARKER,LEGACY_QWEN_TEACHER_MARKER) if item in general_text),'')
    teacher_text=''
    if teacher_marker:
        teacher_at=general_text.index(teacher_marker)
        teacher_text=general_text[teacher_at+len(teacher_marker):]
        general_text=general_text[:teacher_at]
    general_text=add_answer_end_markers(general_text); coding_text=add_answer_end_markers(coding_text)
    teacher_text=add_answer_end_markers(clean_text(teacher_text))
    report(f'Added an end-of-answer marker to {general_text.count(ANSWER_END_MARKER)+teacher_text.count(ANSWER_END_MARKER)+coding_text.count(ANSWER_END_MARKER):,} training examples.')
    vocab=sorted(set(text)|set(string.printable)); stoi={c:i for i,c in enumerate(vocab)}
    base_code_text,multilang_text=split_multilanguage_section(coding_text)
    general_ids=[torch.tensor([stoi[c] for c in source],dtype=torch.long) for source in split_general_sections(general_text)]
    teacher_ids=torch.tensor([stoi.get(c,0) for c in teacher_text],dtype=torch.long) if len(teacher_text)>0 else None
    coding_ids=torch.tensor([stoi[c] for c in base_code_text],dtype=torch.long)
    multilang_ids=torch.tensor([stoi[c] for c in multilang_text],dtype=torch.long)
    if min(map(len,general_ids))<256 or max(len(coding_ids),len(multilang_ids))<512: raise RuntimeError('The training collection is too short for a train/validation split.')
    # Tiny owner-provided sources (such as Asteria's identity facts) still train,
    # but are excluded from validation so they do not shrink the model context.
    general_splits=[max(1,int(len(source)*.95)) if len(source)>=3000 else len(source) for source in general_ids]
    code_split=max(1,int(len(coding_ids)*.9)) if len(coding_ids) else 0
    multi_split=max(1,int(len(multilang_ids)*.9)) if len(multilang_ids) else 0
    train_ids=[source[:split] for source,split in zip(general_ids,general_splits)]
    valid_ids=[source[split:] for source,split in zip(general_ids,general_splits) if len(source)>split]
    train_code,valid_code=coding_ids[:code_split],coding_ids[code_split:]
    train_multi,valid_multi=multilang_ids[:multi_split],multilang_ids[multi_split:]
    code_sources=[len(tokens) for tokens in (train_code,train_multi) if len(tokens)>0]
    validation_general=[len(source) for source in train_ids if len(source)>=3000]
    if not valid_ids or not validation_general: raise RuntimeError('The training collection needs a larger text source for validation.')
    device='cuda' if torch.cuda.is_available() else 'cpu'; block_size=min(128,min(validation_general)//4,min(code_sources)//4); batch_size=training_batch_size(torch,model_config,device)
    report(f'Training mix: about 7/8 general text across {len(train_ids)} sources and 1/8 code, split evenly between existing and multi-language examples · {len(coding_text):,} coding characters')
    if teacher_ids is not None: report(f'Qwen teacher examples loaded as a separate source · {len(teacher_text):,} characters.')
    TinyGPT=model_class(**model_config); model=TinyGPT(len(vocab),block_size=block_size).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    report(f'Training {model_name(model_config)} · {sum(parameter.numel() for parameter in model.parameters()):,} parameters · batch {batch_size} · {device.upper()}')
    step=0
    if checkpoint_path.exists():
        saved=torch.load(checkpoint_path,map_location=device,weights_only=False)
        if saved.get('vocab')==vocab and saved.get('block_size')==block_size and saved.get('model_config',{'n_embd':64,'n_head':4,'n_layer':2})==model_config:
            model.load_state_dict(saved['state']); step=int(saved.get('step',saved.get('steps',0)))
            if saved.get('optimizer'): opt.load_state_dict(saved['optimizer'])
            report(f'Resuming from step {step:,} · {device.upper()}')
        elif (model_config==FACULAE_CONFIG and saved.get('model_config') in FACULAE_PREVIOUS_CONFIGS
              and saved.get('vocab')==vocab and saved.get('block_size')==block_size):
            old_step=int(saved.get('step',saved.get('steps',0)))
            old_config=saved['model_config']; old_layers=old_config['n_layer']
            archive=DATA/f'asteria-1-1-faculae-before-8m-step-{old_step}.pt'
            if archive.exists(): archive=DATA/f'asteria-1-1-faculae-before-8m-step-{old_step}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.pt'
            shutil.copy2(checkpoint_path,archive)
            current_state=model.state_dict()
            compatible={key:value for key,value in saved['state'].items()
                        if key in current_state and current_state[key].shape==value.shape}
            model.load_state_dict(compatible,strict=False)
            with torch.no_grad():
                for index in range(old_layers,FACULAE_CONFIG['n_layer']):
                    block=model.blocks[index]
                    block.attn.out_proj.weight.zero_(); block.attn.out_proj.bias.zero_()
                    block.ff[2].weight.zero_(); block.ff[2].bias.zero_()
            step=old_step
            report(f'Expanded Faculae to about 8.06M parameters at step {step:,}; preserved its {old_layers} trained layers, added identity-start layers, and archived the previous checkpoint at {archive.name}. The optimizer starts fresh.')
        else:
            old_step=int(saved.get('step',saved.get('steps',0)))
            archive=archive_checkpoint(checkpoint_path,old_step)
            report(f'Archived the previous checkpoint at {archive}. Starting the new {model_name(model_config)} from fresh weights at step 0; the training text is kept.')
    else: report(f'Starting continuous training · {device.upper()}')

    def batch(sources,code_source,multi_source,teacher_source=None):
        code_count=batch_size//8
        if random.random()<(batch_size%8)/8: code_count+=1
        teacher_count=max(1,(batch_size-code_count)//16) if teacher_source is not None and len(teacher_source)>block_size+1 else 0
        general_count=batch_size-code_count-teacher_count
        def sample(tokens,count):
            pairs=[]
            for _ in range(count):
                source=random.choice(tokens); start=int(torch.randint(0,len(source)-block_size-1,(1,)).item())
                pairs.append((source[start:start+block_size],source[start+1:start+block_size+1]))
            return [pair[0] for pair in pairs],[pair[1] for pair in pairs]
        xs,ys=sample(sources,general_count)
        code_x=[]; code_y=[]
        for _ in range(code_count):
            use_multi=len(multi_source)>block_size+1 and (not len(code_source) or random.random()<0.5)
            cx,cy=sample([multi_source if use_multi else code_source],1); code_x.extend(cx); code_y.extend(cy)
        teacher_x=[]; teacher_y=[]
        if teacher_count: teacher_x,teacher_y=sample([teacher_source],teacher_count)
        x=torch.stack(xs+code_x+teacher_x).to(device); y=torch.stack(ys+code_y+teacher_y).to(device)
        order=torch.randperm(batch_size,device=device)
        return x[order],y[order]

    def validation_loss():
        model.eval(); losses=[]
        with torch.no_grad():
            for _ in range(8):
                x,y=batch(valid_ids,valid_code,valid_multi); logits=model(x)
                losses.append(float(F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1)).item()))
        model.train(); return sum(losses)/len(losses)

    def save_checkpoint(last_loss):
        payload={'state':model.cpu().state_dict(),'optimizer':opt.state_dict(),'vocab':vocab,'block_size':block_size,
                 'trained_chars':len(text),'steps':step,'step':step,'training_loss':float(last_loss),'model_config':model_config}
        temporary=checkpoint_path.with_suffix('.pt.tmp'); torch.save(payload,temporary); temporary.replace(checkpoint_path); model.to(device)
        val=validation_loss()
        report_row={'step':step,'saved_at':datetime.now(timezone.utc).isoformat(),'training_loss':float(last_loss),
                    'validation_loss':val,'validation_metric':'character-level cross-entropy (nats/character)',
                    'training_characters':len(text),'device':device.upper(),'model':model_name(model_config)}
        latest=DATA/('benchmark-latest.json' if checkpoint_path==CHECKPOINT else f'{checkpoint_path.stem}-benchmark-latest.json')
        latest.write_text(json.dumps(report_row,indent=2)+'\n',encoding='utf8')
        report(f'Checkpoint · step {step:,} · train loss {last_loss:.3f} · validation loss {val:.3f}')
        return report_row

    def publish(row):
        export_vps(path=weights_path,checkpoint=checkpoint_path)
        public_file=public_benchmark_path; history=[]
        public_file.parent.mkdir(parents=True,exist_ok=True)
        if public_file.exists():
            try: history=json.loads(public_file.read_text(encoding='utf8')).get('history',[])
            except (ValueError,OSError): history=[]
        history=(history+[row])[-100:]
        public_file.write_text(json.dumps({'model':model_name(model_config),'note':'Validation loss is character-level cross-entropy, not a standardized chatbot leaderboard score.','latest':row,'history':history},indent=2)+'\n',encoding='utf8')
        lock_path=ROOT/'.asteria-training-publish.lock'; lock_fd=None; deadline=time.time()+600
        while lock_fd is None:
            try:
                lock_fd=os.open(lock_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
                os.write(lock_fd,str(os.getpid()).encode('ascii'))
            except FileExistsError:
                try:
                    owner=int(lock_path.read_text(encoding='ascii').strip())
                    os.kill(owner,0)
                except (ValueError,OSError):
                    lock_path.unlink(missing_ok=True)
                    continue
                if time.time()>=deadline:
                    report('Publish is waiting on another training run; this checkpoint remains saved locally.')
                    return
                time.sleep(1)
        try:
            relative_weights=weights_path.relative_to(ROOT).as_posix()
            relative_benchmark=public_file.relative_to(ROOT).as_posix()
            artifacts=[relative_weights,relative_benchmark]
            subprocess.run(['git','add',*artifacts],cwd=ROOT,check=True,capture_output=True,text=True)
            status=subprocess.run(['git','diff','--cached','--quiet','--',*artifacts],cwd=ROOT,capture_output=True)
            if status.returncode==0:
                report('No public changes to deploy.')
                return
            subprocess.run(['git','commit','--only','-m',f"training: publish {model_name(model_config)} step {step}",'--',*artifacts],cwd=ROOT,check=True,capture_output=True,text=True)
            subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,capture_output=True,text=True)
            report(f'Published {model_name(model_config)} step {step:,} and its benchmark; Vercel will deploy it, then training continues.')
        except (OSError,subprocess.CalledProcessError) as e:
            detail=getattr(e,'stderr','') or str(e)
            report(f'Publish failed; training continues. Check GitHub sign-in/network: {detail[-500:]}')
        finally:
            if lock_fd is not None:
                os.close(lock_fd); lock_path.unlink(missing_ok=True)

    def run_qwen_round():
        nonlocal teacher_ids,text,x,y,logits,loss
        import qwen_feedback
        cache=Path('D:/AsteriaQwenCache')
        if not cache.parent.exists(): cache=Path(os.environ.get('LOCALAPPDATA',str(DATA)))/'AsteriaQwenCache'
        os.environ.setdefault('HF_HOME',str(cache)); os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
        advanced=qwen_feedback.advance_completed_practice_set()
        if advanced: report(f'Previous Qwen practice set was complete; starting random set {advanced[1]}.')
        prompts=json.loads(qwen_feedback.PROMPTS_FILE.read_text(encoding='utf8')) if qwen_feedback.PROMPTS_FILE.exists() else qwen_feedback.load_practice_set()
        if not qwen_feedback.PROMPTS_FILE.exists(): qwen_feedback.write_json(qwen_feedback.PROMPTS_FILE,prompts)
        report(f'Qwen feedback · generating {len(prompts)} answers from the live Faculae weights…')
        attempts=[]
        for index,record in enumerate(prompts,1):
            report(f'Qwen feedback · Asteria answer {index}/{len(prompts)}…')
            attempts.append(generate_training_answer(torch,model,vocab,block_size,
                f"Question: {record['question']}\nAnswer:",device))
        del x,y,logits,loss
        opt.zero_grad(set_to_none=True)
        model.cpu()
        for state in opt.state.values():
            for key,value in state.items():
                if torch.is_tensor(value) and key!='step': state[key]=value.cpu()
        if device=='cuda':
            torch.cuda.synchronize(); torch.cuda.empty_cache()
        try:
            teacher_id,teacher_device,teacher_dtype=qwen_feedback.choose_feedback_teacher(torch)
            report(f'Qwen feedback · checking with {teacher_id} on {teacher_device.upper()}…')
            added,_,_=qwen_feedback.review_attempts(torch,teacher_id,teacher_device,teacher_dtype,
                prompts,attempts,step,report=report)
        finally:
            model.to(device)
            for state in opt.state.values():
                for key,value in state.items():
                    if torch.is_tensor(value) and key!='step': state[key]=value.to(device)
            model.train()
            if device=='cuda': torch.cuda.empty_cache()
        if added:
            include_coding_dataset()
            text=clean_text(CORPUS.read_text(encoding='utf8'))
            teacher_text=add_answer_end_markers(clean_text(QWEN_TEACHER_TEXT.read_text(encoding='utf8')))
            if teacher_text:
                teacher_ids=torch.tensor([stoi.get(char,0) for char in teacher_text],dtype=torch.long)
            report(f'Qwen corrections are now in the active training mix · {added} answer(s) added or improved. Training continues.')

    model.train(); last_loss=float('nan'); last_row=None
    feedback_note=f' · Qwen feedback every {qwen_feedback_every:,} steps' if qwen_feedback_every else ''
    report(f'Continuous training active · checkpoint each {checkpoint_every:,} steps · publish each {publish_every:,} steps{feedback_note} · Ctrl+C saves and publishes before stopping.')
    try:
        while True:
            x,y=batch(train_ids,train_code,train_multi,teacher_ids); logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1)); opt.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            step+=1; last_loss=float(loss.item())
            if step%200==0: report(f'Training step {step:,} · loss {last_loss:.3f} · {device.upper()}')
            if step%checkpoint_every==0:
                last_row=save_checkpoint(last_loss)
            if step%publish_every==0:
                if last_row is None or last_row['step']!=step: last_row=save_checkpoint(last_loss)
                publish(last_row)
            if qwen_feedback_every and step%qwen_feedback_every==0:
                if last_row is None or last_row['step']!=step: last_row=save_checkpoint(last_loss)
                try:
                    run_qwen_round()
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    report(f'Qwen feedback round failed; training continues from the saved checkpoint: {e}')
    except KeyboardInterrupt:
        if math.isnan(last_loss): last_loss=0.0
        last_row=save_checkpoint(last_loss)
        publish(last_row)
        report('Continuous training stopped by you after saving and publishing the latest checkpoint.')

def fine_tune_instructions(steps=1200, callback=None):
    """Instruction-tune a copy of Pleiades on balanced short coding Q&A pairs."""
    torch,_,F=torch_modules(); DATA.mkdir(exist_ok=True)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    report=callback or (lambda message: print(message,flush=True))
    if not CHECKPOINT.exists(): model_checkpoint('asteria-1-pleiades')
    if not CHECKPOINT.exists(): raise RuntimeError('Train Asteria 1 first; its checkpoint is missing.')
    include_coding_dataset()
    saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    vocab=saved['vocab']; stoi={char:index for index,char in enumerate(vocab)}
    block_size=int(saved['block_size']); model_config=saved.get('model_config',MODEL_CONFIG.copy())
    def encode_pairs(path):
        pairs=[]
        for sample in path.read_text(encoding='utf8').split('\n\n'):
            if not sample.startswith('Question: ') or '\nAnswer:' not in sample: continue
            question,answer=sample[len('Question: '):].split('\nAnswer:',1)
            question=clean_text(' '.join(question.split()))[:52]
            answer=clean_text(' '.join(answer.split()))
            if len(question)<3 or len(answer)<8: continue
            prompt='Question: '+question+'\nAnswer:'
            answer=answer[:max(0,block_size-len(prompt))]
            if len(answer)<8: continue
            ids=[stoi.get(char,0) for char in prompt+answer]
            pairs.append((ids,len(prompt)))
        return pairs
    multilingual_pairs=encode_pairs(MULTILANG_TEXT)
    external_pairs=encode_pairs(INSTRUCT_TEXT)
    random.Random(23).shuffle(external_pairs)
    if multilingual_pairs:
        external_pairs=external_pairs[:min(len(multilingual_pairs)//3,1000)]
    pairs=multilingual_pairs+external_pairs
    if len(pairs)<100: raise RuntimeError('Not enough short coding Q&A examples for instruction tuning.')
    random.Random(42).shuffle(pairs)
    split=max(1,int(len(pairs)*0.95)); train_pairs,valid_pairs=pairs[:split],pairs[split:]
    model_class_fn=model_class(**model_config)
    model=model_class_fn(len(vocab),block_size=block_size)
    model.load_state_dict(saved['state'])
    device='cuda' if torch.cuda.is_available() else 'cpu'; model=model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0.01)
    batch_size=32 if device=='cuda' else 8

    def batch(rows):
        picked=[rows[index] for index in torch.randint(0,len(rows),(batch_size,)).tolist()]
        xs=torch.zeros((batch_size,block_size),dtype=torch.long)
        ys=torch.zeros((batch_size,block_size),dtype=torch.long)
        masks=torch.zeros((batch_size,block_size),dtype=torch.float32)
        for row,(ids,prompt_len) in enumerate(picked):
            length=min(block_size,len(ids)-1)
            xs[row,:length]=torch.tensor(ids[:length],dtype=torch.long)
            ys[row,:length]=torch.tensor(ids[1:length+1],dtype=torch.long)
            masks[row,max(0,prompt_len-1):length]=1.0
        return xs.to(device),ys.to(device),masks.to(device)

    def batch_loss():
        x,y,mask=batch(valid_pairs)
        logits=model(x); losses=F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1),reduction='none').view_as(mask)
        return (losses*mask).sum()/mask.sum().clamp_min(1.0)

    best_validation=float('inf'); model.train()
    report(f'Instruction-tuning a copy · {len(multilingual_pairs):,} multi-language and {len(external_pairs):,} extra instruction pairs · {device.upper()} · original Pleiades checkpoint is preserved.')
    for step in range(1,steps+1):
        x,y,mask=batch(train_pairs); logits=model(x)
        losses=F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1),reduction='none').view_as(mask)
        loss=(losses*mask).sum()/mask.sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if step%100==0 or step==steps:
            model.eval()
            with torch.no_grad(): validation=float(batch_loss().item())
            model.train()
            if validation<best_validation:
                best_validation=validation
                payload={'state':model.cpu().state_dict(),'vocab':vocab,'block_size':block_size,
                         'trained_chars':saved.get('trained_chars',0),'steps':step,'step':step,
                         'model_config':model_config,'fine_tuned_from':'Asteria 1-Pleiades',
                         'fine_tune_dataset':'filtered Python/TypeScript instruction examples',
                         'instruction_validation_loss':validation}
                temporary=INSTRUCT_CHECKPOINT.with_suffix('.pt.tmp'); torch.save(payload,temporary); temporary.replace(INSTRUCT_CHECKPOINT); model.to(device)
            if step%500==0 or step==steps: report(f'Instruction tune {step}/{steps} · train loss {loss.item():.3f} · validation loss {validation:.3f} · {device.upper()}')
    _INFERENCE_CACHE.clear()
    report(f'Candidate saved to {INSTRUCT_CHECKPOINT}. Pleiades is unchanged; compare both before publishing the candidate.')

def best_device():
    torch,_,_=torch_modules()
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def generate(prompt,max_chars=None,device='cpu',model_id='asteria-1-pleiades',seed=None,allow_code=True):
    torch,_,_=torch_modules()
    checkpoint=model_checkpoint(model_id)
    if not checkpoint.exists(): raise RuntimeError('Your model has not been trained yet. Run: python app.py train')
    if device=='cuda' and not torch.cuda.is_available(): device='cpu'
    if device=='cpu': torch.set_num_threads(min(8,torch.get_num_threads()))
    key=(str(checkpoint.resolve()),device)
    cached=_INFERENCE_CACHE.get(key)
    if cached is None:
        saved=torch.load(checkpoint,map_location=device,weights_only=False); vocab=saved['vocab']
        model_config=saved.get('model_config',{'n_embd':64,'n_head':4,'n_layer':2})
        TinyGPT=model_class(**model_config); model=TinyGPT(len(vocab),block_size=saved['block_size']).to(device); model.load_state_dict(saved['state']); model.eval()
        cached=(model,vocab,saved['block_size']); _INFERENCE_CACHE[key]=cached
    model,vocab,block_size=cached; stoi={c:i for i,c in enumerate(vocab)}; itos={i:c for i,c in enumerate(vocab)}
    prompt_ids=[stoi.get(c,0) for c in prompt][-block_size:]; idx=torch.tensor([prompt_ids or [0]],dtype=torch.long,device=device)
    if seed is None:
        random.seed(); torch.manual_seed(random.randrange(1_000_000_000))
    else:
        torch.manual_seed(int(seed))
    blocked={stoi[char] for char in '`{}[];<>_#=' if char in stoi} if not allow_code else set()
    code_words=('public','private','protected','static','void','class','interface','implements','extends','function','const','let','var','def','import','package','namespace','console','print','system','string','boolean','execute')
    generated=''; generation_limit=MAX_GENERATION_CHARS if max_chars is None else min(MAX_GENERATION_CHARS,max(1,int(max_chars)))
    with torch.no_grad():
        for _ in range(generation_limit):
            logits=model(idx[:,-block_size:])[:,-1,:]/0.65
            if blocked:
                logits[:,list(blocked)]=-float('inf')
                # Prevent common code words from leaking into plain-text chats.
                # This is a sampling constraint, not a replacement response.
                lower=generated.lower()
                for word in code_words:
                    prefix=word[:-1]
                    start=len(lower)-len(prefix)
                    if start>=0 and lower.endswith(prefix) and (start==0 or not lower[start-1].isalnum()):
                        next_id=stoi.get(word[-1])
                        if next_id is not None: logits[:,next_id]=-float('inf')
            probs=torch.softmax(logits,dim=-1); nxt=torch.multinomial(probs,1); idx=torch.cat([idx,nxt],dim=1)
            generated+=itos.get(int(nxt.item()),'')
            if any(marker in generated for marker in (ANSWER_END_MARKER,'\nQuestion:','\nSource:')): break
    generated=''.join(itos.get(i,'') for i in idx[0].tolist()); reply=generated[len(''.join(itos.get(i,'') for i in prompt_ids)):]
    for marker in (ANSWER_END_MARKER,'\nQuestion:','\nSource:'): reply=reply.split(marker,1)[0]
    return reply.strip()

def append_training_text(text):
    DATA.mkdir(exist_ok=True)
    with CORPUS.open('a',encoding='utf8') as f: f.write('\n\n'+clean_text(text.strip())+'\n')
    return len(text)

def export_vps(path=None,checkpoint=None):
    import numpy as np
    checkpoint=Path(checkpoint) if checkpoint else CHECKPOINT
    if not checkpoint.exists(): raise RuntimeError('Train the model before exporting it.')
    saved=torch_modules()[0].load(checkpoint,map_location='cpu',weights_only=False)
    vocab=saved['vocab']; state=saved['state']; dim=int(state['token.weight'].shape[1])
    layers=1+max(int(k.split('.')[1]) for k in state if k.startswith('blocks.'))
    if any(ord(ch)>127 for ch in vocab): raise RuntimeError('Train the ASCII version before exporting weights.')
    output=Path(path) if path else DATA/'model.bin'; output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as f:
        f.write(struct.pack('<8s6I',b'FREAI001',len(vocab),int(saved['block_size']),dim,4,layers,1))
        f.write(bytes(ord(ch) for ch in vocab))
        names=['token.weight','position.weight']
        for i in range(layers):
            prefix=f'blocks.{i}.'
            names += [prefix+x for x in ('n1.weight','n1.bias','attn.in_proj_weight','attn.in_proj_bias','attn.out_proj.weight','attn.out_proj.bias','n2.weight','n2.bias','ff.0.weight','ff.0.bias','ff.2.weight','ff.2.bias')]
        names += ['norm.weight','norm.bias']
        for name in names:
            array=state[name].detach().cpu().contiguous().numpy().astype('<f4',copy=False)
            f.write(array.tobytes())
    if path is None and (ROOT/'api').is_dir():
        shutil.copyfile(output,ROOT/'api'/'model.bin')
    return output

def export_instruction_candidate():
    output=ROOT/'api'/'models'/'asteria-1-instruct.bin'
    return export_vps(path=output,checkpoint=INSTRUCT_CHECKPOINT)
