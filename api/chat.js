const { generate, readModel } = require('../lib/inference');

function json(res, status, value) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.end(JSON.stringify(value));
}

module.exports = async function handler(req, res) {
  if (req.method !== 'POST') return json(res, 405, {error:'Use POST for chat.'});
  try {
    let payload = req.body;
    if (Buffer.isBuffer(payload)) payload = JSON.parse(payload.toString('utf8'));
    if (typeof payload === 'string') payload = JSON.parse(payload);
    if (!payload || typeof payload !== 'object') throw new Error('Write a message first.');
    if (Number(req.headers['content-length'] || 0) > 100_000) throw new Error('Message is too large.');
    const messages = Array.isArray(payload.messages) ? payload.messages.slice(-7) : [];
    if (!messages.length) throw new Error('Write a message first.');
    let prompt = 'Continue this short helpful assistant conversation. Be clear and accurate.\n';
    prompt += String(payload.context || '').slice(-1800) + '\n';
    for (const message of messages) {
      if (!message || !['user','assistant'].includes(message.role)) continue;
      prompt += (message.role === 'user' ? 'Question: ' : 'Answer: ')
        + String(message.content || '').slice(0,1000) + '\n';
    }
    prompt += 'Answer:';
    const modelId=typeof payload.model==='string'?payload.model:'asteria-1-pleiades';
    const m = readModel(modelId);
    const reply = generate(prompt, 120, modelId);
    return json(res, 200, {reply: reply || 'The model could not form a reply. Try a shorter question.', model:m.name,modelId:m.id});
  } catch (error) {
    const message = String(error && error.message || 'The model could not answer.');
    const badRequest = message === 'Write a message first.' || message === 'Message is too large.' || message.includes('JSON');
    return json(res, badRequest ? 400 : 503, {error:badRequest ? message : 'The model could not answer. Confirm the model weights are deployed.'});
  }
};
