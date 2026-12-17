const { generate, generateChunks, readModel, retrieveCodeExample, codingPrompt } = require('../lib/inference');

function json(res, status, value) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.end(JSON.stringify(value));
}

function isCodingRequest(text) {
  const value=String(text||'').toLowerCase();
  if (/\b(code|coding|program|programming|script|function|method|class|algorithm|debug|bug|syntax|compile|python|javascript|typescript|java|rust|golang|sql|html|css|api|terminal|cli|compiler|variable|loop|software)\b|c\+\+|c#|\bprint\s+(?:stat(?:e)?ment|function|command)\b|\bprint\s*\(/.test(value)) return true;
  return /\b(make|write|build|create|generate|fix|implement)\b.{0,60}\b(app|website|webpage|game|bot|program|script|function|class|code)\b|\bcode\s+me\b/.test(value);
}
module.exports = async function handler(req, res) {
  if (req.method !== 'POST') return json(res, 405, {error:'Use POST for chat.'});
  let streaming=false;
  const event=(type,value)=>res.write(`data: ${JSON.stringify({type,...value})}\n\n`);
  try {
    let payload = req.body;
    if (Buffer.isBuffer(payload)) payload = JSON.parse(payload.toString('utf8'));
    if (typeof payload === 'string') payload = JSON.parse(payload);
    if (!payload || typeof payload !== 'object') throw new Error('Write a message first.');
    if (Number(req.headers['content-length'] || 0) > 100_000) throw new Error('Message is too large.');
    const messages = Array.isArray(payload.messages) ? payload.messages.slice(-7) : [];
    if (!messages.length) throw new Error('Write a message first.');
    const modelId=typeof payload.model==='string'?payload.model:'asteria-1-pleiades';
    const latestUser=[...messages].reverse().find(message=>message&&message.role==='user');
    if (!latestUser) throw new Error('Write a message first.');
    const question=String(latestUser.content||'').trim();
    streaming=payload.stream===true;
    if(streaming){
      res.statusCode=200;
      res.setHeader('Content-Type','text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control','no-cache, no-transform');
      res.setHeader('Connection','keep-alive');
      res.setHeader('X-Accel-Buffering','no');
      if(typeof res.flushHeaders==='function')res.flushHeaders();
      event('status',{message:'Loading the selected model'});
      await new Promise(resolve=>setImmediate(resolve));
    }
    const m = readModel(modelId);
    const explanationInstruction=payload.explain===true?' Explain briefly.':'';
    const context=String(payload.context||'').replace(/\s+/g,' ').trim();
    const questionPrefix='Question: ', contextPrefix='\nContext: ', answerSuffix='\nAnswer:';
    let prompt;
    if (context) {
      const contextBudget=Math.min(context.length,Math.min(40,Math.floor(m.block/3)));
      const questionBudget=Math.max(1,m.block-questionPrefix.length-contextPrefix.length-answerSuffix.length-contextBudget-explanationInstruction.length);
      prompt=questionPrefix+question.slice(0,questionBudget)+explanationInstruction+contextPrefix+context.slice(0,contextBudget)+answerSuffix;
    } else {
      const questionBudget=Math.min(question.length,88-explanationInstruction.length);
      const prior=messages.slice(0,-1).filter(message=>message&&['user','assistant'].includes(message.role))
        .slice(-4).map(message=>(message.role==='user'?'Question: ':'Answer: ')+String(message.content||''))
        .join('\n');
      const historyBudget=Math.max(0,m.block-questionPrefix.length-answerSuffix.length-questionBudget-1);
      const history=historyBudget?prior.slice(-historyBudget):'';
      prompt=(history?history+'\n':'')+questionPrefix+question.slice(0,questionBudget)+explanationInstruction+answerSuffix;
    }
    const codingRequest=isCodingRequest(question);
    if(codingRequest) prompt=codingPrompt(question,retrieveCodeExample(question),m.block);
    // Faculae has eight times as many layers as Pleiades. Keep its serverless
    // CPU response budget short so one answer is less likely to hit Vercel's
    // invocation limit; local GPU generation keeps its separate longer limit.
    const responseBudget=modelId==='asteria-1-1-faculae'?96:undefined;
    if(streaming){
      event('status',{message:'Generating your reply'});
      await new Promise(resolve=>setImmediate(resolve));
      let reply='';
      for(const chunk of generateChunks(prompt,responseBudget,modelId,codingRequest)){
        reply+=chunk;
        event('chunk',{text:chunk});
        await new Promise(resolve=>setImmediate(resolve));
      }
      const clean=reply.split('\nENDOFANSWER')[0].split('\nQuestion:')[0].split('\nSource:')[0].trim();
      event('done',{reply:clean||'The model could not form a reply. Try a shorter question.',model:m.name,modelId:m.id});
      return res.end();
    }
    const reply = generate(prompt, responseBudget, modelId, codingRequest);
    return json(res, 200, {reply: reply || 'The model could not form a reply. Try a shorter question.', model:m.name,modelId:m.id});
  } catch (error) {
    const message = String(error && error.message || 'The model could not answer.');
    if(streaming){
      try{event('error',{error:'The model could not answer. Confirm the model weights are deployed.'});}catch{}
      return res.end();
    }
    const badRequest = message === 'Write a message first.' || message === 'Message is too large.' || message.includes('JSON');
    return json(res, badRequest ? 400 : 503, {error:badRequest ? message : 'The model could not answer. Confirm the model weights are deployed.'});
  }
};
