// Small CPU inference runtime for the binary exported by scratch_ai.py.
const fs = require('fs');
const path = require('path');

const models = new Map();
let codeExamples;
const MAX_GENERATION_CHARS = 512;
const CODE_EXAMPLES_FILE=path.join(__dirname,'..','api','coding-examples.tsv');
const MODEL_FILES = Object.freeze({
  'asteria-0': {file:'models/asteria-0.bin',name:'Asteria 0'},
  'asteria-1-pleiades': {file:'model.bin',name:'Asteria 1-Pleiades'},
  'asteria-1-1-faculae': {file:'models/asteria-1-1-faculae.bin',name:'Asteria 1.1-Faculae'},
  'asteria-1-instruct': {file:'models/asteria-1-instruct.bin',name:'Asteria 1-Pleiades Instruct'},
});
function listModels() {
  return Object.entries(MODEL_FILES).filter(([,model])=>fs.existsSync(path.join(__dirname,'..','api',model.file))).map(([id,model])=>({id,name:model.name}));
}
function readModel(id='asteria-1-pleiades') {
  if (!Object.hasOwn(MODEL_FILES,id)) throw new Error('Choose an available Asteria model.');
  if (models.has(id)) return models.get(id);
  const file = fs.readFileSync(path.join(__dirname, '..', 'api', MODEL_FILES[id].file));
  if (file.toString('ascii', 0, 8) !== 'FREAI001') throw new Error('Invalid FreeAI model file');
  let p = 8;
  const dims = [];
  for (let i = 0; i < 6; i++, p += 4) dims.push(file.readUInt32LE(p));
  const [vocab, block, d, heads, count, version] = dims;
  if (version !== 1 || !vocab || !block || !d || d % heads || count > 64 || vocab > 512 || d > 512 || block > 2048)
    throw new Error('Unsupported FreeAI model dimensions');
  const chars = [...file.subarray(p, p + vocab)]; p += vocab;
  const ids = new Map(chars.map((c, i) => [c, i]));
  function floats(n) {
    const values = new Float32Array(n);
    for (let i = 0; i < n; i++, p += 4) values[i] = file.readFloatLE(p);
    return values;
  }
  const token = floats(vocab * d), pos = floats(block * d), layers = [];
  for (let l = 0; l < count; l++) layers.push({
    n1w: floats(d), n1b: floats(d), qkvw: floats(3*d*d), qkvb: floats(3*d),
    outw: floats(d*d), outb: floats(d), n2w: floats(d), n2b: floats(d),
    ff1w: floats(4*d*d), ff1b: floats(4*d), ff2w: floats(4*d*d), ff2b: floats(d),
  });
  const normw = floats(d), normb = floats(d);
  const model = { id, name:MODEL_FILES[id].name, vocab, block, d, heads, chars, ids, token, pos, layers, normw, normb };
  models.set(id,model);
  return model;
}

function retrieveCodeExample(question) {
  if(!codeExamples) {
    codeExamples=fs.readFileSync(CODE_EXAMPLES_FILE,'utf8').split(/\r?\n/).flatMap(line=>{
      const split=line.indexOf('\t');
      return split<0?[]:[{question:line.slice(0,split),answer:line.slice(split+1)}];
    });
  }
  const stop=new Set(['a','an','and','are','as','at','be','build','can','code','create','do','for','from','function','give','help','how','i','implement','in','into','make','me','of','on','or','please','program','show','the','to','use','using','write']);
  const words=value=>new Set((String(value).toLowerCase().match(/[a-z0-9+#.]+/g)||[]).filter(word=>word.length>1&&!stop.has(word)));
  const wanted=words(question); let best=null,bestScore=0;
  for(const example of codeExamples) {
    const overlap=[...words(example.question)].filter(word=>wanted.has(word)).length;
    const score=overlap/(wanted.size+1);
    if(score>bestScore){best=example;bestScore=score;}
  }
  return best||codeExamples[0]||null;
}

function codingPrompt(question,example,blockSize=128) {
  if(!example)return `Question: ${String(question).slice(-Math.max(1,blockSize-18))}\nAnswer:`;
  const questionPrefix='Question: ',answerPrefix='\nAnswer: ',nextQuestion='\nQuestion: ',suffix='\nAnswer:';
  const available=Math.max(0,blockSize-questionPrefix.length-answerPrefix.length-nextQuestion.length-suffix.length);
  const questionBudget=Math.min(example.question.length,Math.min(20,Math.floor(available/5)));
  const answerBudget=Math.min(example.answer.length,Math.min(36,Math.floor(available/3)));
  const userBudget=Math.max(1,available-questionBudget-answerBudget);
  return (questionPrefix+example.question.slice(0,questionBudget)+answerPrefix+example.answer.slice(0,answerBudget)+nextQuestion+String(question).slice(-userBudget)+suffix).slice(-blockSize);
}

function linear(x, n, input, weights, bias, output) {
  const y = new Float32Array(n * output);
  for (let r = 0; r < n; r++) {
    const xb = r * input, yb = r * output;
    for (let o = 0; o < output; o++) {
      let sum = bias[o], wb = o * input;
      for (let i = 0; i < input; i++) sum += weights[wb + i] * x[xb + i];
      y[yb + o] = sum;
    }
  }
  return y;
}

function layerNorm(x, n, d, weights, bias) {
  const y = new Float32Array(x.length);
  for (let r = 0; r < n; r++) {
    const base = r * d;
    let mean = 0;
    for (let j = 0; j < d; j++) mean += x[base + j];
    mean /= d;
    let variance = 0;
    for (let j = 0; j < d; j++) { const z = x[base+j] - mean; variance += z*z; }
    const inv = 1 / Math.sqrt(variance / d + 1e-5);
    for (let j = 0; j < d; j++) y[base+j] = (x[base+j]-mean)*inv*weights[j]+bias[j];
  }
  return y;
}

function forward(m, ids) {
  const {d, heads, vocab} = m, n = ids.length;
  let x = new Float32Array(n*d);
  for (let t = 0; t < n; t++) for (let j = 0; j < d; j++)
    x[t*d+j] = m.token[ids[t]*d+j] + m.pos[t*d+j];
  for (const layer of m.layers) {
    const z = layerNorm(x,n,d,layer.n1w,layer.n1b);
    const qkv = linear(z,n,d,layer.qkvw,layer.qkvb,3*d), ctx = new Float32Array(n*d), hd = d/heads;
    for (let t = 0; t < n; t++) for (let h = 0; h < heads; h++) {
      const scores = new Float64Array(t+1); let max = -Infinity;
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let j = 0; j < hd; j++) dot += qkv[t*3*d+h*hd+j] * qkv[s*3*d+d+h*hd+j];
        scores[s] = dot / Math.sqrt(hd); if (scores[s] > max) max = scores[s];
      }
      let total = 0;
      for (let s = 0; s <= t; s++) { scores[s] = Math.exp(scores[s]-max); total += scores[s]; }
      for (let j = 0; j < hd; j++) {
        let value = 0;
        for (let s = 0; s <= t; s++) value += scores[s]/total*qkv[s*3*d+2*d+h*hd+j];
        ctx[t*d+h*hd+j] = value;
      }
    }
    const attn = linear(ctx,n,d,layer.outw,layer.outb,d);
    for (let i = 0; i < x.length; i++) x[i] += attn[i];
    const z2 = layerNorm(x,n,d,layer.n2w,layer.n2b);
    const hidden = linear(z2,n,d,layer.ff1w,layer.ff1b,4*d);
    for (let i = 0; i < hidden.length; i++) {
      const a = hidden[i], y = 0.7978845608*(a+0.044715*a*a*a);
      hidden[i] = 0.5*a*(1+Math.tanh(y));
    }
    const ff = linear(hidden,n,4*d,layer.ff2w,layer.ff2b,d);
    for (let i = 0; i < x.length; i++) x[i] += ff[i];
  }
  const z = layerNorm(x,n,d,m.normw,m.normb), logits = new Float64Array(vocab), row = (n-1)*d;
  for (let v = 0; v < vocab; v++) for (let j = 0; j < d; j++) logits[v] += m.token[v*d+j]*z[row+j];
  return logits;
}

function* generateChunks(prompt, maxNew=MAX_GENERATION_CHARS, modelId='asteria-1-pleiades', allowCode=true, chunkSize=8) {
  maxNew = Math.min(MAX_GENERATION_CHARS, Math.max(1, Number(maxNew) || MAX_GENERATION_CHARS));
  const m = readModel(modelId), space = m.ids.get(32) ?? 0;
  const ids = [...Buffer.from(prompt, 'ascii')].map(c => m.ids.get(c) ?? space).slice(-m.block);
  if (!ids.length) ids.push(space);
  let output = '', sent = 0;
  const blocked=allowCode?new Set():new Set([...Buffer.from('`{}[];<>_#=','ascii')].map(c=>m.ids.get(c)).filter(id=>id!==undefined));
  const codeWords=['public','private','protected','static','void','class','interface','implements','extends','function','const','let','var','def','import','package','namespace','console','print','system','string','boolean','execute'];
  for (let step = 0; step < maxNew; step++) {
    const logits = forward(m,ids.slice(-m.block));
    const lower=output.toLowerCase();
    const wordEndBlocked=new Set();
    if(!allowCode) for(const word of codeWords) {
      const prefix=word.slice(0,-1);
      if(lower.endsWith(prefix)) {
        const start=lower.length-prefix.length;
        if(start===0 || !/[a-z0-9]/.test(lower[start-1])) {
          const id=m.ids.get(word[word.length-1]); if(id!==undefined) wordEndBlocked.add(id);
        }
      }
    }
    const order = Array.from({length:m.vocab},(_,i)=>i).filter(i=>!blocked.has(i)&&!wordEndBlocked.has(i)).sort((a,b)=>logits[b]-logits[a]).slice(0,Math.min(20,m.vocab));
    const top = logits[order[0]]/0.65, weights = order.map(i=>Math.exp(logits[i]/0.65-top));
    const total = weights.reduce((a,b)=>a+b,0); let pick = Math.random()*total, chosen=order[0];
    for(let i=0;i<order.length;i++){pick-=weights[i];if(pick<=0){chosen=order[i];break;}}
    const c=m.chars[chosen]; output+=String.fromCharCode(c); ids.push(chosen);
    if(output.length-sent>=chunkSize+12){const safeEnd=output.length-12;yield output.slice(sent,safeEnd);sent=safeEnd;}
    if(output.length>=10&&(output.includes('\nENDOFANSWER')||output.includes('\nQuestion:')||output.includes('\nSource:')))break;
  }
  const visible=output.split('\nENDOFANSWER')[0].split('\nQuestion:')[0].split('\nSource:')[0];
  if(visible.length>sent)yield visible.slice(sent);
}

function generate(prompt, maxNew=MAX_GENERATION_CHARS, modelId='asteria-1-pleiades', allowCode=true) {
  return [...generateChunks(prompt,maxNew,modelId,allowCode)].join('').split('\nENDOFANSWER')[0].split('\nQuestion:')[0].split('\nSource:')[0].trim();
}

module.exports = { readModel, listModels, generate, generateChunks, retrieveCodeExample, codingPrompt };
